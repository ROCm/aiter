# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL FMHA forward accuracy and performance.

gfx950 exercises the default dense inference route against CK and fp32.
gfx1250 exercises the m32x8 prefill kernels.

Two layouts, one table each:
  - ``thd``  packed ``[total_tokens, H, D]``, variable-length via ``cu_seqlens``
  - ``bshd`` batched ``[B, S, H, D]``, uniform ``seq_len``

Covers causal, non-causal, sq != sk, seqlen_k == 0, mixed zero/nonzero batches,
GQA/MQA, attention sink, sliding window, and return_lse.

Both suites drive the public ``aiter.ops.mha`` entry points, so a case is only
swept when the routing in ``aiter/ops/mha.py`` + ``aiter/ops/flydsl/fmha_kernels.py``
lands on the FlyDSL m32x8 kernel; anything else would be testing CK/ASM/Triton.

Usage:
    python op_tests/test_flydsl_mha_fwd.py
"""

import argparse
import itertools
import math
import os
import random
from unittest.mock import patch

# This test exists to exercise the FlyDSL m32x8 kernel, so take every shape it can
# serve away from ASM/CK. Read live by both dispatchers, so setting it here is enough.
os.environ["AITER_ENABLE_EXPERIMENTAL"] = "1"

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import mha
from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_paged_fwd
from aiter.ops.flydsl.kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
    flash_attn_a8w8_m32x8_supported,
)
from aiter.ops.flydsl.kernels.fmha_gfx1250.fmha_fwd_prefill_a16w16_m32x8 import (
    flash_attn_a16w16_m32x8_supported,
    supports_gqa_ratio,
)
from aiter.ops.mha import flash_attn_func, flash_attn_varlen_func
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.test_mha_common import ck_randval_to_dropout_mask
from aiter.utility import dtypes

SUPPORTED_GFX = ["gfx950", "gfx1250"]

# (d_qk, d_v) pairs the FlyDSL kernels can serve at all. Anything else is
# rejected up front rather than silently falling through to CK/Triton.
SUPPORTED_D_QK_V = [
    (256, 256),
    (128, 256),
    (256, 128),
    (192, 128),
    (128, 128),
    (64, 64),
    (256, 64),
    (192, 64),
    (128, 64),
    (64, 128),
]

# Kernels that can be timed per case. "flydsl" is the path under test; "triton"
# is an optional cross-check for plain (no sink / no window) thd configs.
KERNELS = ["flydsl", "triton"]

# Pin the arg-rotation count. Left to itself, run_perftest derives it from
# `free_memory` at call time, so two rows timed in one process rotate a
# different number of times and land in different L2 states -- their `us`
# columns then are not comparable with each other.
_ROTATE = 4

# Timing loop size. This file is a correctness harness: 101 timed iterations per
# row used to dominate a sweep's wall clock for a `us` column nobody reads here.
# Default is now a token loop; `--bench` restores a converged one. Either way,
# measure perf with op_tests/op_benchmarks/flydsl/bench_mha_fwd.py, not with this script.
_ITERS = 3
_WARMUP = 1


# ============================================================================
# Masks / reference
# ============================================================================


def _expand_kv(t, gqa, dim=-2):
    """Broadcast nheads_k KV heads up to nheads_q for the reference."""
    return t if gqa == 1 else t.repeat_interleave(gqa, dim=dim)


def _local_mask(sq, sk, window_left, window_right, device):
    """Sliding-window mask, bottom-right aligned (offset ``sk - sq``). Returns a
    ``[sq, sk]`` bool tensor, True where masked out (outside the band).
    ``window_left``/``window_right == -1`` means infinite on that side.

    Query row ``s`` attends kv col ``j`` in the inclusive band
    ``s + (sk - sq) - left <= j <= s + (sk - sq) + right``, so
    ``_local_mask(sq, sk, -1, 0)`` is exactly the bottom-right causal mask.
    """
    row_idx = torch.arange(sq, device=device, dtype=torch.long).unsqueeze(-1)
    col_idx = torch.arange(sk, device=device, dtype=torch.long)
    offset = sk - sq
    masks = []
    if window_right >= 0:
        masks.append(col_idx > row_idx + offset + window_right)
    if window_left >= 0:
        masks.append(col_idx < row_idx + offset - window_left)
    if not masks:
        return torch.zeros(sq, sk, device=device, dtype=torch.bool)
    m = masks[0]
    for extra in masks[1:]:
        m = torch.logical_or(m, extra)
    return m


def _effective_window(causal, window_size):
    """Effective window: ``causal`` pins the right bound to 0 and leaves the left
    bound as given, matching ``flash_attn_*_m32x8``."""
    return window_size[0], (0 if causal else window_size[1])


def _make_sink(nheads_q, device):
    """Per-head fp32 sink logits in the scaled-score domain (one extra virtual
    zero-value KV column in the softmax denominator). Spread so some heads' sink
    dominates the running max and some are negligible."""
    return torch.linspace(-2.0, 5.0, nheads_q, dtype=torch.float32, device=device)


def _apply_sink(qk, sink):
    """Append the per-head virtual sink column to scaled scores ``qk``
    (``[H_q, sq, sk]``) so softmax/logsumexp pick it up."""
    if sink is None:
        return qk
    sink_col = sink.to(qk.dtype).view(-1, 1, 1).expand(qk.shape[0], qk.shape[1], 1)
    return torch.cat([qk, sink_col], dim=-1)


def run_torch_varlen(q, k, v, cu_q, cu_k, scale, causal, return_lse, sink, window_size):
    """PyTorch reference for varlen THD layout, per-batch.

    Q/K/V may be any element dtype, 8-bit included: everything is upcast to fp32
    here, so the reference sees exactly what the kernel dequantizes.

    Causal is routed through the local (sliding-window) mask: ``causal`` forces
    the effective right window to 0 while leaving the left window as given, so
    ``_local_mask(sq, sk, -1, 0)`` reproduces the pure-causal mask exactly.
    A batch with ``kv_len == 0`` yields O = 0 and LSE = -inf (or ``sink[h]``).
    """
    B = len(cu_q) - 1
    gqa = q.shape[1] // k.shape[1]
    wl, wr = _effective_window(causal, window_size)
    apply_mask = causal or tuple(window_size) != (-1, -1)
    outs, lses = [], []
    for b in range(B):
        sq = cu_q[b + 1] - cu_q[b]
        sk = cu_k[b + 1] - cu_k[b]
        qb = q[cu_q[b] : cu_q[b + 1]].float()
        kb = _expand_kv(k[cu_k[b] : cu_k[b + 1]].float(), gqa)
        vb = _expand_kv(v[cu_k[b] : cu_k[b + 1]].float(), gqa)
        qk = torch.bmm(qb.permute(1, 0, 2), kb.permute(1, 2, 0)) * scale
        if apply_mask:
            qk = qk.masked_fill(
                _local_mask(sq, sk, wl, wr, qk.device).unsqueeze(0), float("-inf")
            )
        qk_aug = _apply_sink(qk, sink)
        if return_lse:
            lses.append(torch.logsumexp(qk_aug, dim=-1))
        p = torch.softmax(qk_aug, dim=-1)
        p = torch.nan_to_num(p, nan=0.0)  # all-masked rows: softmax(-inf) = NaN -> 0
        if sink is not None:
            p = p[..., :-1]  # drop virtual sink column (zero value -> 0 contribution)
        outs.append(torch.bmm(p, vb.permute(1, 0, 2)).permute(1, 0, 2))
    out = torch.cat(outs, dim=0)
    return (out, lses) if return_lse else out


def run_torch_batch(
    q, k, v, scale, causal, return_lse, sink, window_size, dropout_p=0.0, randval=None
):
    """PyTorch reference for batched BSHD layout, per-batch.

    Q/K/V may be any element dtype, 8-bit included (see ``run_torch_varlen``).

    Loops over the batch so peak scratch stays at one ``[H_q, sq, sk]`` score
    matrix instead of ``[B, H_q, sq, sk]``. Causal is routed through the local
    (sliding-window) mask (see ``run_torch_varlen``).
    """
    B, sq, _, _ = q.shape
    sk = k.shape[1]
    gqa = q.shape[2] // k.shape[2]
    wl, wr = _effective_window(causal, window_size)
    apply_mask = causal or tuple(window_size) != (-1, -1)
    outs, lses = [], []
    for b in range(B):
        qb = q[b].float().permute(1, 0, 2)  # [H_q, sq, d_qk]
        kb = _expand_kv(k[b].float(), gqa).permute(1, 0, 2)
        vb = _expand_kv(v[b].float(), gqa).permute(1, 0, 2)
        qk = torch.bmm(qb, kb.transpose(1, 2)) * scale
        if apply_mask:
            qk = qk.masked_fill(
                _local_mask(sq, sk, wl, wr, qk.device).unsqueeze(0), float("-inf")
            )
        qk_aug = _apply_sink(qk, sink)
        if return_lse:
            lses.append(torch.logsumexp(qk_aug, dim=-1))  # [H_q, sq]
        p = torch.softmax(qk_aug, dim=-1)
        p = torch.nan_to_num(p, nan=0.0)
        if sink is not None:
            p = p[..., :-1]
        if dropout_p:
            # Each backend has its own Philox mapping. Reconstruct the
            # mask from its bytes and apply dropout only to the PV weights.
            keep = ck_randval_to_dropout_mask(randval[b], dropout_p) >= 0
            p = p * keep / (1 - dropout_p)
        outs.append(torch.bmm(p, vb).permute(1, 0, 2))  # [sq, H_q, d_v]
    out = torch.stack(outs, dim=0)
    return (out, torch.stack(lses, dim=0)) if return_lse else out  # lse [B, H_q, sq]


# ============================================================================
# Roofline
# ============================================================================


def _flops(shapes, H_q, d_qk, d_v, causal):
    """FLOPs for forward: sum per-batch QK^T + PV, causal halves each batch."""
    total = 0
    for sq, sk in shapes:
        f = H_q * (2 * sq * sk * d_qk + 2 * sq * sk * d_v)
        total += f // 2 if causal else f
    return total


def _nbytes(tot_q, tot_k, H_q, H_kv, d_qk, d_v, elem_size, out_elem_size, return_lse):
    """Q + K + V reads at ``elem_size`` and O (+ LSE) writes at ``out_elem_size``.
    The a8w8 backend reads 1-byte Q/K/V but writes a bf16 O, so the two sizes are
    tracked apart. Ignores re-reads of K/V across M-blocks, so this is the
    compulsory-traffic lower bound."""
    in_elems = tot_q * H_q * d_qk + tot_k * H_kv * d_qk + tot_k * H_kv * d_v
    out_elems = tot_q * H_q * d_v
    n = in_elems * elem_size + out_elems * out_elem_size
    if return_lse:
        n += tot_q * H_q * 4
    return n


# ============================================================================
# Dispatch filter -- only sweep pairs the FlyDSL kernel can serve
# ============================================================================


def _flydsl_serves(d_qk, d_v):
    """True when the FlyDSL m32x8 kernel serves this (d_qk, d_v).

    AITER_ENABLE_EXPERIMENTAL is forced on at import, so both routers hand us every
    pair we support regardless of what ASM or CK would otherwise claim; the pair is
    the only thing left to filter on.
    """
    return (d_qk, d_v) in SUPPORTED_D_QK_V


# ============================================================================
# Timed entry points (module level so run_perftest can rotate their tensor args)
# ============================================================================


def _call_varlen(q, k, v, cu_q, cu_k, max_sq, max_sk, scale, causal, window, lse, sink):
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_sq,
        max_sk,
        softmax_scale=scale,
        causal=causal,
        window_size=window,
        return_lse=lse,
        sink_ptr=sink,
    )


def _call_varlen_triton(
    q, k, v, cu_q, cu_k, max_sq, max_sk, scale, causal, window, lse, sink
):
    """Cross-check candidate. Shares ``_call_varlen``'s signature so the same
    tensors get rotated; ``window``/``lse``/``sink`` are ignored."""
    from aiter.ops.triton.attention.mha import flash_attn_varlen_func as _tri

    return _tri(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_sq,
        max_seqlen_k=max_sk,
        softmax_scale=scale,
        causal=causal,
    )


def _call_batch(q, k, v, scale, causal, window, lse, sink):
    return flash_attn_func(
        q,
        k,
        v,
        softmax_scale=scale,
        causal=causal,
        window_size=window,
        return_lse=lse,
        sink_ptr=sink,
    )


# ============================================================================
# Test functions -- one @benchmark per arg signature, one table each
# ============================================================================


def _build_paged(seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, dtype, device):
    """A paged pool with a PERMUTED page table, plus the dense K/V it spells out.

    The permutation is the point: a kernel that assumes pages are sequential fails
    here. Unreferenced pages are left in the pool so a gather that strays outside the
    page list shows up too."""
    pages = [(sk + page_size - 1) // page_size for sk in seqs_k]
    num_blocks = sum(pages) + 8
    k_pool = _randn_as((num_blocks, page_size, H_kv, d_qk), dtype, device)
    v_pool = _randn_as((num_blocks, page_size, H_kv, d_v), dtype, device)
    page_ids = (
        torch.randperm(num_blocks, device=device).int()[: sum(pages)].contiguous()
    )
    kv_indptr = torch.tensor(
        [0] + list(itertools.accumulate(pages)), dtype=dtypes.i32, device=device
    )
    last_lens = torch.tensor(
        [sk - (p - 1) * page_size if p else 0 for sk, p in zip(seqs_k, pages)],
        dtype=dtypes.i32,
        device=device,
    )
    k_flat = k_pool.view(-1, H_kv, d_qk)
    v_flat = v_pool.view(-1, H_kv, d_v)
    k_dense, v_dense = [], []
    for b, sk in enumerate(seqs_k):
        ids = page_ids[kv_indptr[b] : kv_indptr[b + 1]].tolist()
        rows = [slice(i * page_size, (i + 1) * page_size) for i in ids]
        # An empty-KV sequence owns no pages, so there is nothing to concatenate.
        k_dense.append(
            torch.cat([k_flat[r] for r in rows], 0)[:sk] if rows else k_flat[:0]
        )
        v_dense.append(
            torch.cat([v_flat[r] for r in rows], 0)[:sk] if rows else v_flat[:0]
        )
    return (
        k_pool,
        v_pool,
        page_ids,
        kv_indptr,
        last_lens,
        torch.cat(k_dense, 0),
        torch.cat(v_dense, 0),
    )


@benchmark()
def test_flydsl_mha_fwd_paged(
    seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, dtype, causal, lse, sink, window
):
    """Paged KV: the pool is page-indexed, Q is ragged exactly as in thd."""
    device = "cuda"
    tot_q, tot_k = sum(seqs_q), sum(seqs_k)
    q = _randn_as((tot_q, H_q, d_qk), dtype, device)
    cu_q = torch.tensor(
        [0] + list(itertools.accumulate(seqs_q)), dtype=dtypes.i32, device=device
    )
    cu_k = torch.tensor(
        [0] + list(itertools.accumulate(seqs_k)), dtype=dtypes.i32, device=device
    )
    k_pool, v_pool, page_ids, kv_indptr, last_lens, k_dense, v_dense = _build_paged(
        seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, dtype, device
    )
    scale = 1.0 / math.sqrt(d_qk)
    sink_t = _make_sink(H_q, device) if sink else None
    ref_result = run_torch_varlen(
        q,
        k_dense,
        v_dense,
        cu_q.tolist(),
        cu_k.tolist(),
        scale,
        causal,
        lse,
        sink_t,
        window,
    )
    ref, ref_lses = ref_result if lse else (ref_result, None)

    # No CK candidate: mha_batch_prefill does not compile on gfx1250 -- its tile
    # distributions static_assert on wave64 -- so there is no paged baseline here.
    def _run():
        return flydsl_flash_attn_paged_fwd(
            q,
            k_pool,
            v_pool,
            cu_q,
            kv_indptr,
            page_ids,
            kv_last_page_lens=last_lens,
            max_seqlen_q=max(seqs_q),
            max_seqlen_k=max(seqs_k),
            causal=causal,
            return_lse=lse,
            window_size=window,
            sink=sink_t,
        )

    flops = _flops(list(zip(seqs_q, seqs_k)), H_q, d_qk, d_v, causal)
    nbytes = _nbytes(
        tot_q, tot_k, H_q, H_kv, d_qk, d_v, q.element_size(), q.element_size(), lse
    )
    ret = {"gfx": get_gfx_runtime()}
    data, us = run_perftest(_run)
    out, out_lse = data if lse else (data, None)
    ret["flydsl us"] = us
    ret["flydsl TFLOPS"] = flops / us / 1e6
    ret["flydsl TB/s"] = nbytes / us / 1e6
    err = checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=1e-2,
        msg="flydsl: paged out",
    )
    if out_lse is not None:
        # same [nheads_q, total_q] fp32 convention the thd path asserts
        assert out_lse.dtype == torch.float32, f"lse dtype {out_lse.dtype}"
        assert tuple(out_lse.shape) == (
            H_q,
            tot_q,
        ), f"bad paged lse shape {tuple(out_lse.shape)}"
        for b in range(len(seqs_q)):
            err = max(
                err,
                checkAllclose(
                    ref_lses[b],
                    out_lse[:, cu_q[b] : cu_q[b + 1]],
                    rtol=1e-2,
                    atol=1e-2,
                    msg=f"flydsl: paged lse b{b}",
                ),
            )
    ret["flydsl err"] = err
    return ret


@benchmark()
def test_flydsl_mha_fwd_descale(seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, dtype, causal):
    """Per-tensor fp8 descales: q/k scale the logits, v scales O alone.

    Besides the usual error against a reference, this checks two invariants that
    pin the fold itself and do not depend on fp8 noise: descales of 1.0 must
    reproduce the no-descale path bit for bit, and v_descale must scale O exactly.
    """
    device = "cuda"
    cu_q, cu_k = [0], [0]
    for sq, sk in zip(seqs_q, seqs_k):
        cu_q.append(cu_q[-1] + sq)
        cu_k.append(cu_k[-1] + sk)
    total_q, total_k = cu_q[-1], cu_k[-1]
    max_sq, max_sk = max(seqs_q), max(seqs_k)
    q_dtype, kv_dtype = dtype
    q = _randn_as((total_q, H_q, d_qk), q_dtype, device)
    k = _randn_as((total_k, H_kv, d_qk), kv_dtype, device)
    v = _randn_as((total_k, H_kv, d_v), kv_dtype, device)
    cu_q_t = torch.tensor(cu_q, dtype=torch.int32, device=device)
    cu_k_t = torch.tensor(cu_k, dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(d_qk)

    def _d(x):
        return torch.full((1,), x, dtype=torch.float32, device=device)

    qd, kd, vd = _d(0.37), _d(1.9), _d(0.6)

    def _run(q_s, k_s, v_s, sc=scale):
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q_t,
            cu_k_t,
            max_sq,
            max_sk,
            softmax_scale=sc,
            causal=causal,
            q_descale=q_s,
            k_descale=k_s,
            v_descale=v_s,
        )

    # the kernel sees raw fp8 and applies the descales, so the reference pre-scales
    ref = run_torch_varlen(
        q.float() * qd,
        k.float() * kd,
        v.float() * vd,
        cu_q,
        cu_k,
        scale,
        causal,
        False,
        None,
        (-1, -1),
    )

    ret = {"gfx": get_gfx_runtime()}
    out, us = run_perftest(lambda: _run(qd, kd, vd))
    flops = _flops(list(zip(seqs_q, seqs_k)), H_q, d_qk, d_v, causal)
    nbytes = _nbytes(total_q, total_k, H_q, H_kv, d_qk, d_v, q.element_size(), 2, False)
    ret["flydsl us"] = us
    ret["flydsl TFLOPS"] = flops / us / 1e6
    ret["flydsl TB/s"] = nbytes / us / 1e6
    ret["flydsl err"] = checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=1e-2,
        msg="flydsl: fp8 descale",
    )

    # descale 1.0 == no descale, bit for bit
    one = _d(1.0)
    base = flash_attn_varlen_func(
        q, k, v, cu_q_t, cu_k_t, max_sq, max_sk, softmax_scale=scale, causal=causal
    )
    ret["identity"] = bool(torch.equal(base, _run(one, one, one)))
    # O scales exactly with v_descale: x4 shifts the bf16 exponent and leaves the
    # mantissa alone, so round(4x) == 4*round(x) and this is bitwise, not approximate.
    # (A magnitude threshold is wrong here -- non-causal O is ~30x smaller.)
    scaled = _run(one, one, _d(4.0))
    ret["v_scale_ok"] = bool(torch.equal(scaled, (base.float() * 4.0).to(base.dtype)))
    ret["qk_fold_ok"] = bool(
        torch.equal(base, _run(_d(2.0), _d(2.0), one, sc=scale / 4))
    )
    return ret


@benchmark()
def test_flydsl_mha_fwd_paged_descale(
    seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, dtype, causal
):
    """Per-tensor fp8 descales over a PAGED pool.

    Carries the thd descale invariants (identity, exact v scaling, the q/k fold) and
    adds the one that is specific to this path: the same descales over the paged pool
    must agree with the thd kernel over the dense K/V the pool spells out. That pins
    the paged fold against the already-trusted thd fold rather than against torch.
    """
    device = "cuda"
    q_dtype, kv_dtype = dtype
    tot_q, tot_k = sum(seqs_q), sum(seqs_k)
    q = _randn_as((tot_q, H_q, d_qk), q_dtype, device)
    cu_q = torch.tensor(
        [0] + list(itertools.accumulate(seqs_q)), dtype=dtypes.i32, device=device
    )
    cu_k = torch.tensor(
        [0] + list(itertools.accumulate(seqs_k)), dtype=dtypes.i32, device=device
    )
    k_pool, v_pool, page_ids, kv_indptr, last_lens, k_dense, v_dense = _build_paged(
        seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, kv_dtype, device
    )
    scale = 1.0 / math.sqrt(d_qk)

    def _d(x):
        return torch.full((1,), x, dtype=torch.float32, device=device)

    qd, kd, vd = _d(0.37), _d(1.9), _d(0.6)

    def _run(q_s, k_s, v_s, sc=scale):
        return flydsl_flash_attn_paged_fwd(
            q,
            k_pool,
            v_pool,
            cu_q,
            kv_indptr,
            page_ids,
            kv_last_page_lens=last_lens,
            max_seqlen_q=max(seqs_q),
            max_seqlen_k=max(seqs_k),
            softmax_scale=sc,
            causal=causal,
            q_descale=q_s,
            k_descale=k_s,
            v_descale=v_s,
        )

    # the kernel sees raw fp8 and applies the descales, so the reference pre-scales
    ref = run_torch_varlen(
        q.float() * qd,
        k_dense.float() * kd,
        v_dense.float() * vd,
        cu_q.tolist(),
        cu_k.tolist(),
        scale,
        causal,
        False,
        None,
        (-1, -1),
    )

    ret = {"gfx": get_gfx_runtime()}
    out, us = run_perftest(lambda: _run(qd, kd, vd))
    assert out is not None, "paged descale declined -- the gate rejected a served case"
    flops = _flops(list(zip(seqs_q, seqs_k)), H_q, d_qk, d_v, causal)
    nbytes = _nbytes(
        tot_q,
        tot_k,
        H_q,
        H_kv,
        d_qk,
        d_v,
        q.element_size(),
        k_pool.element_size(),
        False,
    )
    ret["flydsl us"] = us
    ret["flydsl TFLOPS"] = flops / us / 1e6
    ret["flydsl TB/s"] = nbytes / us / 1e6
    ret["flydsl err"] = checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=1e-2,
        msg="flydsl: paged fp8 descale",
    )

    # the paged fold against the thd fold, same descales over the dense K/V
    ret["vs thd err"] = checkAllclose(
        flash_attn_varlen_func(
            q,
            k_dense,
            v_dense,
            cu_q,
            cu_k,
            max(seqs_q),
            max(seqs_k),
            softmax_scale=scale,
            causal=causal,
            q_descale=qd,
            k_descale=kd,
            v_descale=vd,
        ).to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=1e-2,
        msg="flydsl: paged vs thd descale",
    )

    # descale 1.0 == no descale, bit for bit
    one = _d(1.0)
    base = _run(None, None, None)
    ret["identity"] = bool(torch.equal(base, _run(one, one, one)))
    # O scales exactly with v_descale: x4 shifts the bf16 exponent and leaves the
    # mantissa alone, so round(4x) == 4*round(x) -- bitwise, not approximate.
    scaled = _run(one, one, _d(4.0))
    ret["v_scale_ok"] = bool(torch.equal(scaled, (base.float() * 4.0).to(base.dtype)))
    ret["qk_fold_ok"] = bool(
        torch.equal(base, _run(_d(2.0), _d(2.0), one, sc=scale / 4))
    )
    return ret


@benchmark()
def test_flydsl_mha_fwd_varlen(
    seqs_q,
    seqs_k,
    H_q,
    H_kv,
    d_qk,
    d_v,
    dtype,
    causal,
    return_lse,
    sink,
    window,
    kernels,
):
    """One varlen (thd) case. ``seqs_q``/``seqs_k`` are per-batch lengths."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    assert (d_qk, d_v) in SUPPORTED_D_QK_V, f"unsupported d_qk/d_v {(d_qk, d_v)}"
    assert H_q % H_kv == 0, f"nheads_q={H_q} must be a multiple of nheads_kv={H_kv}"

    B = len(seqs_q)
    cu_q = [0]
    cu_k = [0]
    for s in seqs_q:
        cu_q.append(cu_q[-1] + s)
    for s in seqs_k:
        cu_k.append(cu_k[-1] + s)
    total_q, total_k = cu_q[-1], cu_k[-1]
    max_sq, max_sk = max(seqs_q), max(seqs_k)

    q_dtype, kv_dtype = dtype
    q = _randn_as((total_q, H_q, d_qk), q_dtype, device)
    k = _randn_as((total_k, H_kv, d_qk), kv_dtype, device)
    v = _randn_as((total_k, H_kv, d_v), kv_dtype, device)
    cu_q_t = torch.tensor(cu_q, dtype=torch.int32, device=device)
    cu_k_t = torch.tensor(cu_k, dtype=torch.int32, device=device)

    scale = 1.0 / math.sqrt(d_qk)
    sink_t = _make_sink(H_q, device) if sink else None

    ref_result = run_torch_varlen(
        q, k, v, cu_q, cu_k, scale, causal, return_lse, sink_t, window
    )
    ref, ref_lses = ref_result if return_lse else (ref_result, None)

    candidates = {"flydsl": _call_varlen}
    # Triton has no sink / sliding-window support here, and its 8-bit kernel wants
    # descales ``_call_varlen_triton`` does not pass (plus its own hdim rule), so
    # cross-check it only on plain 16-bit configs; elsewhere its column stays nan.
    _b8_case = q_dtype in _B8_TORCH or kv_dtype in _B8_TORCH
    if "triton" in kernels and not sink and tuple(window) == (-1, -1) and not _b8_case:
        candidates["triton"] = _call_varlen_triton

    flops = _flops(list(zip(seqs_q, seqs_k)), H_q, d_qk, d_v, causal)
    _out_esize = 2 if q_dtype in _B8_TORCH else q.element_size()
    nbytes = _nbytes(
        total_q,
        total_k,
        H_q,
        H_kv,
        d_qk,
        d_v,
        q.element_size(),
        _out_esize,
        return_lse,
    )

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        data, us = run_perftest(
            fn,
            q,
            k,
            v,
            cu_q_t,
            cu_k_t,
            max_sq,
            max_sk,
            scale,
            causal,
            window,
            return_lse and name == "flydsl",
            sink_t,
            num_rotate_args=_ROTATE,
            num_iters=_ITERS,
            num_warmup=_WARMUP,
        )
        # Only the flydsl call was asked for an LSE.
        if isinstance(data, (tuple, list)):
            out = data[0]
            lse = data[1] if (return_lse and name == "flydsl") else None
        else:
            out, lse = data, None

        assert tuple(out.shape) == (
            total_q,
            H_q,
            d_v,
        ), f"{name}: bad out shape {tuple(out.shape)}"
        err = checkAllclose(
            ref,
            out.float(),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{name} thd out: ",
        )

        if lse is not None:
            # Kernel LSE is fp32 [nheads_q, total_q] (the aiter varlen convention,
            # asserted here because test_mha_varlen.py, test_flydsl_fmha.py and the
            # bwd test all slice it as lse[:, cu[b]:cu[b+1]]); the reference is
            # per batch [nheads_q, sq]. Empty-KV batches carry -inf (or sink[h])
            # and are compared the same way -- isclose(-inf, -inf) holds.
            assert lse.dtype == torch.float32, f"lse dtype {lse.dtype}"
            assert tuple(lse.shape) == (
                H_q,
                total_q,
            ), f"bad thd lse shape {tuple(lse.shape)}"
            for b in range(B):
                got = lse[:, cu_q[b] : cu_q[b + 1]]
                if seqs_k[b] == 0:
                    exp_lse = (
                        sink_t.view(-1, 1).expand(H_q, seqs_q[b])
                        if sink_t is not None
                        else torch.full((H_q, seqs_q[b]), float("-inf"), device=device)
                    )
                else:
                    exp_lse = ref_lses[b]
                err = max(
                    err,
                    checkAllclose(
                        exp_lse,
                        got,
                        rtol=1e-2,
                        atol=1e-2,
                        msg=f"{name} thd lse batch {b}: ",
                    ),
                )

        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_flydsl_mha_fwd_batch(
    B, sq, sk, H_q, H_kv, d_qk, d_v, dtype, causal, return_lse, sink, window
):
    """One batched (bshd) case: ``[B, S, H, D]``, uniform seq_len, no cu_seqlens."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    assert (d_qk, d_v) in SUPPORTED_D_QK_V, f"unsupported d_qk/d_v {(d_qk, d_v)}"
    assert H_q % H_kv == 0, f"nheads_q={H_q} must be a multiple of nheads_kv={H_kv}"

    q_dtype, kv_dtype = dtype
    q = _randn_as((B, sq, H_q, d_qk), q_dtype, device)
    k = _randn_as((B, sk, H_kv, d_qk), kv_dtype, device)
    v = _randn_as((B, sk, H_kv, d_v), kv_dtype, device)

    scale = 1.0 / math.sqrt(d_qk)
    sink_t = _make_sink(H_q, device) if sink else None

    ref_result = run_torch_batch(q, k, v, scale, causal, return_lse, sink_t, window)
    ref, ref_lse = ref_result if return_lse else (ref_result, None)

    flops = _flops([(sq, sk)] * B, H_q, d_qk, d_v, causal)
    _out_esize = 2 if q_dtype in _B8_TORCH else q.element_size()
    nbytes = _nbytes(
        B * sq,
        B * sk,
        H_q,
        H_kv,
        d_qk,
        d_v,
        q.element_size(),
        _out_esize,
        return_lse,
    )

    ret = {"gfx": get_gfx_runtime()}
    data, us = run_perftest(
        _call_batch,
        q,
        k,
        v,
        scale,
        causal,
        window,
        return_lse,
        sink_t,
        num_rotate_args=_ROTATE,
        num_iters=_ITERS,
        num_warmup=_WARMUP,
    )
    out, lse = data if return_lse else (data, None)

    assert tuple(out.shape) == (
        B,
        sq,
        H_q,
        d_v,
    ), f"bad out shape {tuple(out.shape)}"
    err = checkAllclose(ref, out.float(), rtol=1e-2, atol=1e-2, msg="flydsl bshd out: ")
    if lse is not None:
        # Kernel LSE is fp32 [B, nheads_q, sq], the layout test_mha.py asserts.
        assert lse.dtype == torch.float32, f"lse dtype {lse.dtype}"
        assert tuple(lse.shape) == (
            B,
            H_q,
            sq,
        ), f"bad bshd lse shape {tuple(lse.shape)}"
        err = max(
            err,
            checkAllclose(ref_lse, lse, rtol=1e-2, atol=1e-2, msg="flydsl bshd lse: "),
        )

    ret["flydsl us"] = us
    ret["flydsl TFLOPS"] = flops / us / 1e6
    ret["flydsl TB/s"] = nbytes / us / 1e6
    ret["flydsl err"] = err
    return ret


# ============================================================================
# Shapes
# ============================================================================

# thd: (seqs_q, seqs_k, nheads_q, nheads_kv) -- per-batch lengths.
THD_SHAPES = [
    # --- basic sq == sk ---
    ([128], [128], 1, 1),
    ([184], [184], 128, 128),
    ([341], [341], 128, 128),
    ([5], [5], 128, 128),
    # --- multi-batch ---
    ([481, 100, 401], [481, 100, 401], 128, 128),
    # --- sq != sk ---
    ([128], [512], 1, 1),
    ([128], [256], 1, 1),
    ([128, 128], [512, 512], 1, 1),
    ([128], [512], 2, 2),
    ([128, 128], [256, 256], 2, 2),
    # --- sq << sk (decode-like) ---
    ([72], [600], 1, 1),
    ([72], [600], 2, 2),
    ([1], [512], 1, 1),
    ([1], [512], 2, 2),
    ([16], [1024], 2, 2),
    ([72, 72], [600, 600], 2, 2),
    ([1, 128], [512, 1024], 2, 2),
    ([72, 1], [600, 256], 4, 4),
    # --- noncausal various sq/sk ---
    ([128, 256], [128, 256], 1, 1),
    ([128, 256], [256, 384], 2, 2),
    ([300], [300], 2, 2),
    ([128, 128], [256, 256], 4, 4),
    # --- cu_q != cu_k (chunked prefill) ---
    ([693, 692, 461], [693, 692, 701], 128, 128),
    # --- seqlen_k == 0 (output must be all zeros) ---
    ([128], [0], 1, 1),
    ([256], [0], 2, 2),
    ([128, 128], [0, 0], 1, 1),
    ([300], [0], 4, 4),
    # --- mixed seqlen_k == 0 (some batches zero) ---
    ([128, 128], [0, 128], 1, 1),
    ([128, 128, 128], [0, 0, 128], 1, 1),
    # --- GQA (nheads_q > nheads_kv) ---
    ([128], [128], 2, 1),
    ([256], [256], 8, 1),  # MQA
    ([341], [341], 8, 2),  # non-tile-multiple seq
    ([512], [512], 16, 4),
    ([128], [128], 32, 1),  # gqa 32: packed rows are a head SLICE, not whole seqs
    ([128], [128], 48, 1),  # gqa 48: only num_q_tiles=1 packs it
    ([128], [512], 6, 3),  # non-power-of-two nheads
    ([128, 256], [256, 384], 8, 2),  # multi-batch, sq != sk
    ([72], [600], 32, 4),  # decode-like
    ([481, 100, 401], [481, 100, 401], 32, 8),
    ([128, 128], [0, 128], 8, 2),  # mixed seqlen_k == 0
    # --- skewed varlen: grid.x is sized by the longest sequence, so the short ones'
    # trailing tiles own no query and must skip the core (prefix-cached agentic turns)
    ([1, 5, 300, 13, 2048], [1025, 2053, 2348, 1037, 4096], 16, 2),
    ([1, 1, 1024], [512, 2048, 1024], 8, 1),
    # ... and with seqlen_k == 0: those tiles also skip the zero fill
    ([1, 300, 13], [0, 2048, 0], 8, 2),
    ([1024], [1024], 32, 4),
    # --- larger shapes ---
    ([512], [512], 128, 128),
    ([1024], [1024], 128, 128),
    ([256, 256, 256, 256], [256, 256, 256, 256], 128, 128),
    ([128], [2048], 128, 128),
    ([1], [512], 128, 128),
]

# bshd: (batch, seqlen_q, seqlen_k, nheads_q, nheads_kv).
BSHD_SHAPES = [
    # --- basic sq == sk ---
    (1, 128, 128, 1, 1),
    (1, 128, 128, 8, 8),
    (2, 256, 256, 8, 8),
    (4, 512, 512, 8, 8),
    # --- non-tile-multiple / tiny seq ---
    (1, 5, 5, 8, 8),
    (1, 341, 341, 4, 4),
    (2, 184, 184, 4, 4),
    # --- sq != sk ---
    (1, 128, 512, 1, 1),
    (2, 128, 512, 4, 4),
    (2, 300, 1024, 2, 2),
    # --- sq << sk (decode-like) ---
    (1, 1, 512, 8, 8),
    (2, 16, 1024, 4, 4),
    # --- GQA (nheads_q > nheads_kv) ---
    (1, 128, 128, 2, 1),
    (2, 256, 256, 8, 1),  # MQA
    (1, 341, 341, 8, 2),  # non-tile-multiple seq
    (2, 512, 512, 16, 4),
    (1, 128, 128, 32, 1),  # gqa 32: packed rows are a head SLICE, not whole seqs
    (1, 128, 128, 48, 1),  # gqa 48: only num_q_tiles=1 packs it
    (1, 128, 512, 6, 3),  # non-power-of-two nheads, sq != sk
    (1, 16, 1024, 32, 4),  # decode-like
    (2, 1024, 1024, 32, 8),
    # --- larger shapes ---
    (1, 2048, 2048, 8, 8),
    (1, 4096, 4096, 4, 4),
]


def _rand_seqs(B, max_sq, max_sk, rng):
    """Random per-batch lengths with ``1 <= sq_i <= sk_i <= max_sk``."""
    if min(max_sq, max_sk) < 1:
        raise SystemExit(
            f"--rand-seqlens draws in [1, len] and has no form at zero "
            f"(got -sq {max_sq} -sk {max_sk})"
        )
    seqs_k = [rng.randint(1, max_sk) for _ in range(B)]
    seqs_q = [rng.randint(1, min(max_sq, sk)) for sk in seqs_k]
    return seqs_q, seqs_k


def _gqa_packs(H_q, H_kv):
    """True when the router will serve this head pair (same rule, same source)."""
    return H_q % H_kv == 0 and supports_gqa_ratio(H_q // H_kv)


# Per-axis values present in the built-in lists; an axis the user does not name
# inherits these, so a partial -b/-nh/-nhkv/-sq/-sk run is no longer silently ignored.
_AXIS_DEFAULTS = {
    "batch_size": sorted(
        {len(sq) for sq, _, _, _ in THD_SHAPES} | {B for B, *_ in BSHD_SHAPES}
    ),
    "nheads": sorted(
        {h for *_, h, _ in THD_SHAPES} | {h for _, _, _, h, _ in BSHD_SHAPES}
    ),
    "nheads_kv": sorted({k for *_, k in THD_SHAPES} | {k for *_, k in BSHD_SHAPES}),
    "seqlen_q": sorted(
        {x for sq, _, _, _ in THD_SHAPES for x in sq}
        | {sq for _, sq, _, _, _ in BSHD_SHAPES}
    ),
    "seqlen_k": sorted(
        {x for _, sk, _, _ in THD_SHAPES for x in sk}
        | {sk for _, _, sk, _, _ in BSHD_SHAPES}
    ),
}


def _shape_lists(args):
    """``(thd, bshd)`` shape lists for this run.

    With no ``-b/-nh/-nhkv/-sq/-sk`` at all, the curated built-in lists run as-is.
    Name any of them and the sweep becomes the cross product of those axes, each
    unnamed axis taking the values it has in the built-in lists (``_AXIS_DEFAULTS``).
    ``--max-cases`` then bounds what that product costs. With ``--rand-seqlens N``
    each combination contributes N random varlen draws instead of one uniform shape.
    """
    named = [args.batch_size, args.nheads, args.nheads_kv, args.seqlen_q, args.seqlen_k]
    if not any(named):
        if args.rand_seqlens:
            aiter.logger.warning(
                "--rand-seqlens needs one of -b/-nh/-nhkv/-sq/-sk; using built-in shapes"
            )
        return THD_SHAPES, BSHD_SHAPES

    def axis(name, given):
        vals = given or _AXIS_DEFAULTS[name]
        if args.rand_seqlens and not given and name.startswith("seqlen"):
            # The curated empty-KV cases contribute 0, which has no random form; they
            # stay covered by the built-in lists.
            vals = [v for v in vals if v > 0]
        return vals

    # -nhkv unset falls back to -nh (plain MHA) as the flag documents; only with neither
    # given does it take the built-in values.
    kv_heads = args.nheads_kv or args.nheads or _AXIS_DEFAULTS["nheads_kv"]
    rng = random.Random(args.seed)
    thd, bshd, skipped = [], [], 0
    for B, H_q, H_kv, sq, sk in itertools.product(
        axis("batch_size", args.batch_size),
        axis("nheads", args.nheads),
        kv_heads,
        axis("seqlen_q", args.seqlen_q),
        axis("seqlen_k", args.seqlen_k),
    ):
        if not _gqa_packs(H_q, H_kv):
            skipped += 1
            continue
        bshd.append((B, sq, sk, H_q, H_kv))
        for _ in range(args.rand_seqlens or 1):
            if args.rand_seqlens:
                seqs_q, seqs_k = _rand_seqs(B, sq, sk, rng)
            else:
                seqs_q, seqs_k = [sq] * B, [sk] * B
            thd.append((seqs_q, seqs_k, H_q, H_kv))
    if skipped:
        aiter.logger.warning(
            "skipped %d head combos the router declines (nheads %% nheads_kv, or a "
            "GQA ratio whose head group would split across waves)",
            skipped,
        )
    if not thd and not bshd:
        raise SystemExit(
            "no requested shape survives the head-packing invariant -- nothing to run"
        )
    return thd, bshd


_B8_TORCH = (torch.float8_e4m3fn, torch.float8_e5m2)
# dtypes.str2Dtype knows "fp8" (e4m3) but has no name for e5m2.
_EXTRA_DTYPES = {"bf8": torch.float8_e5m2}


def _one_dtype(name):
    """One element-dtype name, e.g. ``bf16``/``fp16``/``fp8``/``bf8``."""
    name = str(name).strip()
    try:
        return _EXTRA_DTYPES.get(name) or dtypes.str2Dtype(name)
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"bad dtype {name!r}: {exc}") from exc


def _backend_serves_dtypes(q_dtype, kv_dtype):
    """Does the gfx1250 backend accept this (q, kv) dtype pair? Metadata only.

    Ask the kernel's own gate rather than hardcoding a list here -- a pair the kernel
    cannot express (today, q and kv differing) then reports as declined instead of
    failing mid-run. The gate's dtype clause is hdim-independent, so one served hdim
    stands in for all of them and the dtype axis can be filtered up front like the
    hdim one."""
    meta = torch.device("meta")
    q = torch.empty(16, 8, 128, dtype=q_dtype, device=meta)
    k = torch.empty(16, 2, 128, dtype=kv_dtype, device=meta)
    v = torch.empty(16, 2, 128, dtype=kv_dtype, device=meta)
    gate = (
        flash_attn_a8w8_m32x8_supported
        if q_dtype in _B8_TORCH
        else flash_attn_a16w16_m32x8_supported
    )
    return bool(gate("varlen", q, k, v))


def _randn_as(shape, dtype, device):
    """``randn`` in ``dtype``; 8-bit has no randn, so round a scaled fp32 draw. The
    0.3 keeps e4m3 well inside range so the fp8 error stays representative."""
    if dtype in _B8_TORCH:
        return (torch.randn(*shape, dtype=torch.float32, device=device) * 0.3).to(dtype)
    return torch.randn(*shape, dtype=dtype, device=device)


def _str2d_qk_v(v):
    """Parse a ``d_qk,d_v`` pair and check it against ``SUPPORTED_D_QK_V``."""
    pair = dtypes.str2tuple(v)
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or tuple(pair) not in [tuple(p) for p in SUPPORTED_D_QK_V]
    ):
        raise argparse.ArgumentTypeError(
            f"d_qk,d_v must be one of {SUPPORTED_D_QK_V}, got {v!r}"
        )
    return tuple(pair)


def _str2window(v):
    """Parse a ``left,right`` sliding-window bound. ``i``/``inf`` (or ``-1``) mean
    infinite on that side; ``i`` is preferred because argparse reads a leading
    ``-1`` as an option string."""
    try:
        parts = [p.strip().lower() for p in v.strip("()").split(",")]
        if len(parts) != 2:
            raise ValueError("expected two comma-separated bounds")
        return tuple(-1 if p in ("i", "inf", "-1") else int(p) for p in parts)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"invalid window: {v}") from e


def summarize(title, rows):
    if not rows:
        aiter.logger.warning("%s: no case routes to FlyDSL for this config", title)
        return
    df = pd.DataFrame(rows)
    aiter.logger.info("%s (markdown):\n%s", title, df.to_markdown(index=False))


def check_routing_declines():
    """Options m32x8 cannot honour must never reach it -- they belong to CK.

    Both escapes found so far (padded cu_seqlens, logits_soft_cap) were silent: the
    kernel ran and returned plausible-looking numbers computed under the wrong contract.
    A numeric sweep cannot catch that, so assert on the dispatch itself.
    """
    import aiter.ops.flydsl.fmha_kernels as fk

    dev, L, D, H, H_kv = "cuda", 128, 64, 8, 2
    cu = torch.tensor([0, L], dtype=dtypes.i32, device=dev)
    q = torch.randn(L, H, D, dtype=dtypes.bf16, device=dev)
    k = torch.randn(L, H_kv, D, dtype=dtypes.bf16, device=dev)
    v = torch.randn(L, H_kv, D, dtype=dtypes.bf16, device=dev)

    served = {}
    real = fk.flydsl_flash_attn_varlen_fwd

    def spy(*a, **kw):
        out = real(*a, **kw)
        served["hit"] = out is not None
        return out

    def ran_on_flydsl(**kw):
        served.clear()
        fk.flydsl_flash_attn_varlen_fwd = spy
        try:
            flash_attn_varlen_func(q, k, v, cu, cu, L, L, causal=True, **kw)
        finally:
            fk.flydsl_flash_attn_varlen_fwd = real
        return served.get("hit", False)

    assert ran_on_flydsl(), "baseline d64/64 should be served by m32x8"
    for label, kw in [
        ("logits_soft_cap", {"logits_soft_cap": 20.0}),
        # the screen keys off presence, not value -- these never reach the kernel
        ("cu_seqlens_q_padded", {"cu_seqlens_q_padded": cu}),
        ("cu_seqlens_k_padded", {"cu_seqlens_k_padded": cu}),
    ]:
        assert not ran_on_flydsl(**kw), f"{label} must not route to m32x8"
    aiter.logger.info("routing: m32x8 correctly declines %d unsupported options", 3)


@benchmark()
def test_dense_inference(B, sq, sk, h, hk, d, dtype, causal, lse, dropout_p, layout):
    """Compare both public dispatches on the same BSHD inputs."""

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype)

    if layout == "qkv":
        assert sq == sk and h == hk
        q, k, v = rand(B, sq, 3, h, d).unbind(2)
    elif layout == "bhsd":
        q = rand(B, h, sq, d).transpose(1, 2)
        k, v = rand(2, B, hk, sk, d).transpose(2, 3).unbind(0)
    else:
        q = rand(B, sq, h, d)
        k, v = rand(2, B, sk, hk, d).unbind(0)

    def forward():
        return flash_attn_func(
            q,
            k,
            v,
            dropout_p=dropout_p,
            causal=causal,
            return_lse=lse,
            return_attn_probs=bool(dropout_p),
        )

    pairs = sum(max(0, sk - i) for i in range(sq)) if causal else sq * sk
    flops = 4 * B * h * d * pairs
    nbytes = _nbytes(B * sq, B * sk, h, hk, d, d, dtype.itemsize, dtype.itemsize, lse)
    if dropout_p:
        nbytes += B * h * sq * sk
    ret = {"gfx": get_gfx_runtime()}
    # Simulate a build without FlyDSL for the CK baseline.
    for name in ("flydsl", "ck"):
        with (
            patch.object(mha, "_FLYDSL_AVAILABLE", name == "flydsl"),
            patch.object(mha, "_mha_fwd_ck", wraps=mha._mha_fwd_ck) as ck,
        ):
            data, us = run_perftest(
                forward, num_rotate_args=1, num_iters=_ITERS, num_warmup=_WARMUP
            )
            assert ck.called == (
                name == "ck"
            ), f"{name} unexpectedly called CK {ck.call_count} times"
        out = data[0] if isinstance(data, tuple) else data
        randval = data[-1] if dropout_p else None
        if dropout_p:
            assert randval.dtype == torch.uint8 and randval.shape == (B, h, sq, sk)
            kept = ck_randval_to_dropout_mask(randval, dropout_p) >= 0
            assert abs(kept.float().mean().item() - (1 - dropout_p)) < 0.01
        ref = run_torch_batch(
            q, k, v, d**-0.5, causal, lse, None, (-1, -1), dropout_p, randval
        )
        if lse:
            ref, ref_lse = ref
            assert data[1].dtype == torch.float32 and data[1].shape == (B, h, sq)
            assert (
                checkAllclose(ref_lse, data[1], rtol=1e-3, atol=1e-3, msg=f"{name} LSE")
                == 0
            )
        assert out.dtype == dtype and out.shape == q.shape
        rtol, atol = (2e-2, 1e-2) if dtype == dtypes.bf16 else (1e-3, 1e-3)
        err = checkAllclose(ref, out.float(), rtol=rtol, atol=atol, msg=f"{name} dense")
        assert err == 0, f"{name} mismatch fraction {err}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def check_dense_routing():
    """Check the architecture and optional dependency at the CK boundary."""
    q, k, v = torch.randn(3, 2, 129, 6, 80, dtype=dtypes.bf16, device="cuda")
    with patch.object(mha, "_mha_fwd_ck", side_effect=AssertionError("unexpected CK")):
        flash_attn_func(q, k, v, num_splits=2)
        out, lse = flash_attn_func(q, k[:, :0], v[:, :0], return_lse=True)
        assert out.count_nonzero() == 0 and torch.isposinf(lse).all()

    with patch.object(
        mha, "_mha_fwd_ck", return_value=(torch.empty_like(q), None, None, None)
    ) as ck:
        with patch.object(mha, "get_gfx_runtime", return_value="gfx942"):
            flash_attn_func(q, k, v)
            ck.assert_called_once()
        ck.reset_mock()
        with patch.object(mha, "_FLYDSL_AVAILABLE", False):
            flash_attn_func(q, k, v)
            ck.assert_called_once()


def check_dense_auto_dispatch():
    """Changing ENABLE_CK must not change the dense BF16 kernel or result."""
    torch.manual_seed(19)
    with (
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "0"}),
        patch.object(
            mha, "fmha_fwd_bf16_opus_fwd", wraps=mha.fmha_fwd_bf16_opus_fwd
        ) as opus,
        patch.object(mha, "fmha_v3_fwd", wraps=mha.fmha_v3_fwd) as asm,
        patch.object(mha, "mha_fwd", wraps=mha.mha_fwd) as fly,
    ):
        os.environ.pop("AITER_ENABLE_FMHA_OPUS", None)
        os.environ.pop("AITER_DISABLE_FMHA_OPUS", None)
        for d, sq, causal, grad, expected in (
            (64, 512, False, False, fly),
            (128, 1024, False, False, fly),
            (128, 2048, True, False, opus),
            (128, 2048, True, True, fly),
            (192, 512, False, False, asm),
            (192, 512, True, False, fly),
            (192, 4096, False, False, opus),
            (192, 4096, True, False, asm),
        ):
            qkv = [
                torch.randn(
                    1,
                    sq,
                    h,
                    dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=grad,
                )
                for h, dim in ((16, d), (4, d), (4, min(d, 128)))
            ]
            outputs = []
            for ck in (True, False):
                for fn in (opus, asm, fly):
                    fn.reset_mock()
                with patch.object(mha, "ENABLE_CK", ck):
                    outputs.append(flash_attn_func(*qkv, causal=causal))
                assert sum(fn.call_count for fn in (opus, asm, fly)) == 1
                expected.assert_called_once()
            assert torch.equal(*outputs)
            assert torch.isfinite(outputs[0]).all()


def check_dense_fp8_dispatch():
    """Verify the automatic FP8 choices and the explicit dense override."""
    from aiter.ops.flydsl import fmha_kernels as fm

    torch.manual_seed(42)
    with (
        patch.object(mha, "ENABLE_CK", True),
        patch.object(mha, "fmha_v3_fwd", wraps=mha.fmha_v3_fwd) as asm,
        patch.object(
            fm, "flydsl_flash_attn_batch_fwd", wraps=fm.flydsl_flash_attn_batch_fwd
        ) as native,
        patch.object(fm, "flydsl_mha_fwd", wraps=fm.flydsl_mha_fwd) as dense,
        patch.object(
            fm, "_dense_cast_fp8_qkv", side_effect=AssertionError("unexpected QKV cast")
        ),
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "0"}),
    ):
        for d, dv, sq, sk, h, causal, per_head, expected in (
            (128, 128, 1024, 1024, 16, False, False, dense),
            (256, 256, 1024, 1024, 16, False, False, dense),
            (128, 128, 2048, 2048, 32, False, False, asm),
            (128, 128, 2048, 2048, 32, True, False, dense),
            (256, 256, 4096, 4096, 16, False, False, asm),
            (128, 128, 1, 4096, 32, False, False, native),
            (128, 128, 1, 2048, 32, False, False, dense),
            (192, 128, 4096, 4096, 16, False, False, native),
            (192, 128, 3072, 3072, 32, False, False, dense),
            (128, 128, 2048, 2048, 32, False, True, dense),
            (192, 128, 4096, 4096, 16, False, True, dense),
        ):
            q, k, v = [
                torch.randn(1, s, heads, dim, device="cuda").to(torch.float8_e4m3fn)
                for s, heads, dim in ((sq, h, d), (sk, h // 4, d), (sk, h // 4, dv))
            ]
            shape = (1, h // 4) if per_head else (1,)
            scales = [torch.rand(shape, device="cuda") * 0.4 + 0.8 for _ in range(3)]
            for force in (False, True) if expected is not dense else (False,):
                for fn in (asm, native, dense):
                    fn.reset_mock()
                os.environ["AITER_FORCE_FLYDSL_MHA_FWD"] = str(int(force))
                out = aiter.flash_attn_fp8_pertensor_func(
                    q, k, v, *scales, causal=causal
                )
                assert sum(fn.call_count for fn in (asm, native, dense)) == 1
                (dense if force else expected).assert_called_once()
                assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def check_dense_fast_paths():
    """Check the unified dense route and the explicit FlyDSL override."""
    from aiter.ops.triton.attention import mha as triton_mha
    from aiter.ops.triton.attention import mha_v3 as triton_v3

    torch.manual_seed(24)

    def unexpected(*args, **kwargs):
        raise AssertionError("forced dense attention launched another backend")

    def rand(s, h, d):
        return torch.randn(2, s, h, d, device="cuda", dtype=torch.bfloat16)

    q = rand(193, 4, 128)
    with (
        patch.object(mha, "ENABLE_CK", False),
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "0"}),
        patch.object(triton_mha, "flash_attn_func", return_value=q) as fallback,
    ):
        assert mha._supports_dense_flydsl(q, q)
        assert not mha._force_dense_flydsl(q, q)
        with patch.object(mha, "_FLYDSL_AVAILABLE", False):
            flash_attn_func(q, q, q)
            fallback.assert_called_once()
        fallback.reset_mock()
        wide = rand(32, 4, 512)
        flash_attn_func(wide, wide, wide)
        fallback.assert_called_once()

    with patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}):
        assert mha._force_dense_flydsl(q, q)
        with patch.object(mha, "get_gfx_runtime", return_value="gfx942"):
            assert not mha._force_dense_flydsl(q, q)
        with patch.object(mha, "_FLYDSL_AVAILABLE", False):
            assert not mha._force_dense_flydsl(q, q)

    with (
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}),
        patch.object(mha, "fmha_fwd_bf16_opus_fwd", unexpected),
        patch.object(mha, "fmha_v3_fwd", unexpected),
        patch.object(mha, "fmha_v3_bwd", unexpected),
        patch.object(triton_mha, "flash_attn_func", unexpected),
        patch.object(triton_v3, "flash_attn_func", unexpected),
    ):
        with (
            patch.object(mha, "ENABLE_CK", False),
            patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "0"}),
        ):
            k, v = rand(256, 2, 128), rand(256, 2, 128)
            out, lse, scores = torch.compile(flash_attn_func, fullgraph=True)(
                q, k, v, dropout_p=0.25, return_lse=True, return_attn_probs=True
            )
            assert scores.shape == (2, 4, 193, 256) and scores.dtype == torch.float32
            assert abs((scores < 0).float().mean().item() - 0.25) < 0.01
            # Reconstruct the dropout mask from the signed Triton-style scores.
            mask = torch.where(scores < 0, 255, 0).byte()
            ref, ref_lse = run_torch_batch(
                q, k, v, 128**-0.5, False, True, None, (-1, -1), 0.25, mask
            )
            torch.testing.assert_close(out.float(), ref, rtol=0.02, atol=0.01)
            torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
            args = tuple(t.float().requires_grad_() for t in (q, k, v))
            out, scores = flash_attn_func(*args, return_attn_probs=True)
            assert scores is None
            ref = run_torch_batch(*args, 128**-0.5, False, False, None, (-1, -1))
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
            do = torch.randn_like(out)
            torch.testing.assert_close(
                torch.autograd.grad(out, args, do),
                torch.autograd.grad(ref, args, do),
                rtol=1e-4,
                atol=2e-5,
            )
            _, lse = flash_attn_func(q, k[:, :0], v[:, :0], return_lse=True)
            assert lse.count_nonzero() == 0
        with (
            patch.object(mha, "ENABLE_CK", True),
            patch.dict(os.environ, {"AITER_ENABLE_FMHA_OPUS": "1"}),
        ):
            for sink in (None, _make_sink(4, "cuda")):
                out, lse = flash_attn_func(
                    q, k[:, :0], v[:, :0], return_lse=True, sink_ptr=sink
                )
                assert out.count_nonzero() == 0
                if sink is None:
                    assert torch.isneginf(lse).all()
                else:
                    torch.testing.assert_close(lse, sink[None, :, None].expand_as(lse))

        for ck, opus, d, dv in (
            (True, True, 64, 64),
            (True, True, 192, 128),
            (True, False, 128, 128),
            (False, False, 128, 128),
            (False, True, 192, 128),
        ):
            os.environ["AITER_ENABLE_FMHA_OPUS"] = str(int(opus))
            os.environ["AITER_DISABLE_FMHA_OPUS"] = str(int(not opus))
            qkv = (rand(193, 4, d), rand(256, 2, d), rand(256, 2, dv))
            for t in qkv:
                t.requires_grad_()
            with patch.object(mha, "ENABLE_CK", ck):
                fn = (
                    flash_attn_func
                    if ck
                    else torch.compile(flash_attn_func, fullgraph=True)
                )
                out, lse = fn(*qkv, causal=True, return_lse=True, deterministic=False)
            ref, ref_lse = run_torch_batch(*qkv, d**-0.5, True, True, None, (-1, -1))
            torch.testing.assert_close(out.float(), ref, rtol=0.02, atol=0.01)
            torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
            # The forward choice must survive a changed environment at backward.
            do = torch.randn_like(out)
            with patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "0"}):
                grads = torch.autograd.grad(out, qkv, do)
            ref_grads = torch.autograd.grad(ref, qkv, do.float())
            for actual, expected in zip(grads, ref_grads):
                torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.02)

        for d, per_head in ((128, False), (128, True), (256, True)):
            qkv = tuple(
                x.to(torch.float8_e4m3fn)
                for x in (rand(193, 4, d), rand(256, 2, d), rand(256, 2, d))
            )
            shape = (2, 2) if per_head else (1,)
            scales = [torch.rand(*shape, device="cuda") * 0.5 + 0.7 for _ in qkv]
            inputs = [
                x.float()
                * (
                    s.repeat_interleave(x.size(2) // 2, 1)[:, None, :, None]
                    if per_head
                    else s
                )
                for x, s in zip(qkv, scales)
            ]
            ref, ref_lse = run_torch_batch(*inputs, d**-0.5, True, True, None, (-1, -1))
            for ck in ((True, False) if per_head else (True,)):
                with (
                    patch.object(mha, "ENABLE_CK", ck),
                    patch.dict(
                        os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": str(int(ck))}
                    ),
                ):
                    out = aiter.flash_attn_fp8_pertensor_func(
                        *qkv, *scales, causal=True
                    )
                assert out.dtype == (torch.bfloat16 if ck else torch.float32)
                tol = 0.01 if per_head else 0.1
                torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
            fn = (
                torch.compile(flash_attn_func, fullgraph=True)
                if d == 256
                else flash_attn_func
            )
            out, lse = fn(
                *qkv,
                q_descale=scales[0],
                k_descale=scales[1],
                v_descale=scales[2],
                causal=True,
                return_lse=True,
            )
            assert out.dtype == torch.bfloat16
            torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
            torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)


def check_dense_training(alibi, compiled):
    """Exercise combined features and differentiate an independent fp32 softmax."""
    torch.manual_seed(17)
    b, h, hk, sq, sk, d, dv = 2, 4, 2, 43, 79, 64, 40
    device = torch.device("cuda")
    dtype = torch.float16

    def view(shape):
        # Misaligned base and non-vector row strides, including the backward inputs.
        return torch.randn(*shape[:-1], shape[-1] + 1, device=device, dtype=dtype)[
            ..., 1:
        ].requires_grad_()

    q, k, v = view((b, sq, h, d)), view((b, sk, hk, d)), view((b, sk, hk, dv))
    sink = torch.linspace(-1, 3, h, device=device, requires_grad=True)
    bias = (
        None
        if alibi
        else torch.randn(sq, sk, device=device, dtype=dtype, requires_grad=True)
    )
    slopes = (
        torch.linspace(0.01, 0.1, b * h, device=device).view(b, h).requires_grad_()
        if alibi
        else None
    )
    cuq = torch.tensor([0, 43, 72], device=device, dtype=torch.int32)
    cuk = torch.tensor([0, 79, 133], device=device, dtype=torch.int64)

    def train(q, k, v, bias, slopes, sink):
        return flash_attn_func(
            q,
            k,
            v,
            bias=bias,
            alibi_slopes=slopes,
            sink_ptr=sink,
            dropout_p=0.25,
            window_size=(13, 4, 3),
            cu_seqlens_q=cuq,
            cu_seqlens_kv=cuk,
            return_lse=True,
            return_attn_probs=True,
        )

    if compiled:
        train = torch.compile(train, fullgraph=True)
    inputs = (q, k, v, bias, slopes, sink)
    out, lse, rand = train(*inputs)
    do = torch.randn_like(out)
    out.backward(do)
    ref = [None if x is None else x.detach().float().requires_grad_() for x in inputs]
    qr, kr, vr, br, ar, sr = ref
    score = (
        qr.transpose(1, 2)
        @ kr.repeat_interleave(h // hk, 2).permute(0, 2, 3, 1)
        * d**-0.5
    )
    i = torch.arange(sq, device=device)[None, None, :, None]
    j = torch.arange(sk, device=device)[None, None, None, :]
    qlen = cuq.diff()[:, None, None, None]
    klen = cuk.diff()[:, None, None, None]
    center = i + klen - qlen
    visible = (j < klen) & (j <= center + 4) & ((j >= center - 13) | (j < 3))
    if alibi:
        score = score - ar[:, :, None, None] * (j - center).abs()
    else:
        score = score + br
    scores = torch.cat(
        [
            score.masked_fill(~visible, -torch.inf),
            sr[None, :, None, None].expand(b, -1, sq, 1),
        ],
        -1,
    )
    expected_lse = scores.logsumexp(-1).masked_fill((i >= qlen).squeeze(-1), -torch.inf)
    p = scores.softmax(-1)[..., :sk].masked_fill(i >= qlen, 0.0)
    p = p * (ck_randval_to_dropout_mask(rand, 0.25) >= 0) / 0.75
    expected = (p @ vr.repeat_interleave(h // hk, 2).transpose(1, 2)).transpose(1, 2)
    expected.backward(do.float())
    assert checkAllclose(expected_lse, lse, rtol=1e-3, atol=1e-3) == 0
    assert checkAllclose(expected, out.float(), rtol=1e-3, atol=1e-3) == 0
    for name, a, r in zip(("Q", "K", "V", "bias", "ALiBi", "sink"), inputs, ref):
        if a is not None:
            assert a.grad is not None
            assert (
                checkAllclose(
                    r.grad, a.grad.float(), rtol=1e-2, atol=4e-3, msg=f"d{name}"
                )
                == 0
            )


def check_dense_vector_inputs():
    """Check offset views, four-key bias loads and the padded epilogue together."""
    from aiter.ops.flydsl.kernels import tensor_shim

    torch.manual_seed(123)
    sq, sk = 193, 260

    def offset_view(n, h):
        return torch.randn(3, n, h, 65, device="cuda", dtype=dtypes.bf16)[..., 1:]

    q, k, v = offset_view(sq, 4), offset_view(sk, 2), offset_view(sk, 2)
    bias = torch.randn(sq, sk, device=q.device, dtype=q.dtype)
    cuq = torch.tensor([0, sq, sq + 51, sq + 51], device=q.device, dtype=torch.int32)
    cuk = torch.tensor([0, sk, sk + 73, sk + 74], device=q.device, dtype=torch.int64)
    q[1, 51:] = torch.nan
    k[1, 73:] = torch.nan
    v[1, 73:] = torch.nan
    with patch.object(tensor_shim, "ptr_arg", wraps=tensor_shim.ptr_arg) as ptr:
        out, lse = flash_attn_func(
            q, k, v, bias=bias, cu_seqlens_q=cuq, cu_seqlens_kv=cuk, return_lse=True
        )
    # A clone or an eager dtype conversion would still give the right result.
    passed = {call.args[0].data_ptr() for call in ptr.call_args_list}
    assert all(t.data_ptr() in passed for t in (q, k, v, bias, cuq, cuk))
    for b, (rows, keys) in enumerate(((sq, sk), (51, 73), (0, 1))):
        assert out[b, rows:].count_nonzero() == 0
        assert torch.isneginf(lse[b, :, rows:]).all()
        if not rows:
            continue
        qb = q[b, :rows].float().transpose(0, 1)
        kb = _expand_kv(k[b, :keys].float(), 2).transpose(0, 1)
        vb = _expand_kv(v[b, :keys].float(), 2).transpose(0, 1)
        logits = (qb @ kb.transpose(1, 2)) * 0.125 + bias[:rows, :keys].float()
        ref = (logits.softmax(-1) @ vb).transpose(0, 1)
        assert checkAllclose(ref, out[b, :rows].float(), rtol=2e-2, atol=1e-2) == 0
        assert (
            checkAllclose(logits.logsumexp(-1), lse[b, :, :rows], rtol=1e-3, atol=1e-3)
            == 0
        )


def check_dense_long_forward():
    """Exercise both pipeline schedules, including a late softmax rebase."""
    from aiter.ops.flydsl.kernels import fmha_dense_long_gfx950 as long_fwd

    torch.manual_seed(73)
    with (
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}),
        patch.object(
            long_fwd, "build_long_fwd", wraps=long_fwd.build_long_fwd
        ) as build,
    ):
        for d, dv in ((64, 64), (128, 128), (192, 128)):
            q = torch.randn(2, 2048, 16, d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(2, 2176, 4, d, device="cuda", dtype=q.dtype)
            v = torch.randn(2, 2176, 4, dv, device="cuda", dtype=q.dtype)
            q[..., 0] = 4
            k[:, -64:, :, 0] = 32
            out = flash_attn_func(q, k, v)
            build.assert_called_once()
            build.reset_mock()
            ref = run_torch_batch(q, k, v, d**-0.5, False, False, None, (-1, -1))
            assert checkAllclose(ref, out.float(), rtol=2e-2, atol=1e-2) == 0
            # A partial final key tile still needs the masked kernel.
            flash_attn_func(q, k[:, :-1].contiguous(), v[:, :-1].contiguous())
            build.assert_not_called()


def check_dense_fp8_mfma():
    """Check the direct dense E4M3 path, including partial tiles and GQA."""
    from aiter.ops.flydsl import fmha_kernels as fm

    torch.manual_seed(123)
    with (
        patch.dict(os.environ, {"AITER_FORCE_FLYDSL_MHA_FWD": "1"}),
        patch.object(mha, "fmha_v3_fwd", side_effect=AssertionError("unexpected ASM")),
        patch.object(
            fm,
            "flydsl_flash_attn_batch_fwd",
            side_effect=AssertionError("unexpected dual-wave"),
        ),
        patch.object(
            fm, "_dense_cast_fp8_qkv", side_effect=AssertionError("unexpected QKV cast")
        ),
    ):
        for d, dv, sq, sk, causal, per_head in (
            (64, 96, 71, 259, True, False),
            (128, 128, 512, 512, False, False),
            (192, 128, 257, 193, True, False),
            (256, 256, 257, 513, False, True),
            (256, 256, 1024, 1024, False, False),
            (320, 64, 128, 512, True, False),
            (320, 96, 193, 217, False, False),
        ):
            qkv = [
                (torch.randn(2, s, heads, dim, device="cuda") * 32).to(
                    torch.float8_e4m3fn
                )
                for s, heads, dim in ((sq, 8, d), (sk, 2, d), (sk, 2, dv))
            ]
            scales = [
                (torch.rand((2, 2) if per_head else (1,), device="cuda") * 0.4 + 0.75)
                / 32
                for _ in qkv
            ]
            inputs = [
                x.float()
                * (
                    s.repeat_interleave(x.size(2) // 2, 1)[:, None, :, None]
                    if per_head
                    else s
                )
                for x, s in zip(qkv, scales)
            ]
            ref, ref_lse = run_torch_batch(
                *inputs, d**-0.5, causal, True, None, (-1, -1)
            )
            out, lse = flash_attn_func(
                *qkv,
                causal=causal,
                return_lse=True,
                q_descale=scales[0],
                k_descale=scales[1],
                v_descale=scales[2],
            )
            assert out.dtype == torch.bfloat16
            tol = 0.01 if per_head else 0.1
            assert checkAllclose(ref, out.float(), rtol=tol, atol=tol) == 0
            torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
            if per_head:
                with patch.object(mha, "ENABLE_CK", False):
                    fp32 = aiter.flash_attn_fp8_pertensor_func(
                        *qkv, *scales, causal=causal
                    )
                assert fp32.dtype == torch.float32
                assert checkAllclose(ref, fp32, rtol=0.01, atol=0.01) == 0


def check_dense_fp8_cast():
    """Check the fused vector cast and the unaligned and strided fallbacks."""
    from aiter.ops.flydsl.fmha_kernels import _dense_cast_fp8_qkv
    from aiter.ops.flydsl.kernels import fmha_dense_gfx950 as dense

    # Include the subnormals and both signed zeros. Exclude the two NaN codes.
    codes = torch.arange(256, device="cuda").byte()
    codes[127] = 0
    codes[255] = 128
    raw = codes.repeat(10).view(torch.float8_e4m3fn)
    q, k, v = raw[:2048], raw[8:264], raw[16:88]
    with patch.object(
        dense, "build_fp8_qkv_cast", wraps=dense.build_fp8_qkv_cast
    ) as cast:
        for inputs in ((q, k, v), (q, raw[1:257], v), (q[::2], k, v), (q, k, v[:-1])):
            result = _dense_cast_fp8_qkv(*inputs)
            for actual, src in zip(result, inputs):
                assert torch.equal(
                    actual.view(torch.int16), src.bfloat16().view(torch.int16)
                )
        cast.assert_called_once()


def check_dense_tiled_backward():
    """Check tiled MHA/GQA, causal edges, Philox replay and fixed-order reduction."""
    from aiter.ops.flydsl.kernels import fmha_dense_bwd_gfx950 as generic

    torch.manual_seed(42)
    for sq, sk, h, hk, d, dv, causal, dropout, dtype in (
        (128, 128, 8, 2, 64, 64, False, 0.1, dtypes.bf16),
        (160, 160, 6, 2, 64, 64, False, 0.25, dtypes.fp16),
        (256, 192, 4, 4, 64, 64, False, 0.0, dtypes.bf16),
        (512, 512, 8, 2, 64, 64, False, 0.1, dtypes.bf16),
        (160, 96, 4, 4, 128, 128, False, 0.0, dtypes.fp16),
        (256, 256, 8, 2, 128, 128, True, 0.0, dtypes.bf16),
        (192, 320, 6, 2, 192, 128, False, 0.0, dtypes.bf16),
        (32, 32, 4, 1, 192, 128, True, 0.0, dtypes.fp16),
        (256, 256, 8, 2, 192, 128, True, 0.0, dtypes.bf16),
    ):
        q = torch.randn(2, sq, h, d, dtype=dtype, device="cuda")
        k = torch.randn(2, sk, hk, d, dtype=dtype, device="cuda")
        v = torch.randn(2, sk, hk, dv, dtype=dtype, device="cuda")
        scale = d**-0.5
        out, lse, rand, state = aiter.mha_fwd(
            q, k, v, dropout, scale, causal, -1, -1, 0, True, bool(dropout)
        )
        do = torch.randn_like(out)
        args = (do, q, k, v, out, lse, dropout, scale, causal, -1, -1, True)
        with patch.object(
            generic,
            "build_dense_bwd",
            side_effect=AssertionError("missed tiled kernel"),
        ):
            grads = aiter.mha_bwd(*args, rng_state=state)[:3]
            replay = aiter.mha_bwd(*args, rng_state=state)[:3]
        inputs = [x.float().requires_grad_() for x in (q, k, v)]
        ref = run_torch_batch(
            *inputs, scale, causal, False, None, (-1, -1), dropout, rand
        )
        ref.backward(do.float())
        rtol, atol = (2e-2, 1e-2) if dtype == dtypes.bf16 else (1e-2, 2e-3)
        for x, grad, again in zip(inputs, grads, replay):
            assert torch.equal(grad, again)
            assert checkAllclose(x.grad, grad.float(), rtol=rtol, atol=atol) == 0


def check_direct_dense():
    """Preallocated non-contiguous output and the low-level four-tensor ABI."""
    q = torch.randn(2, 33, 6, 80, device="cuda", dtype=dtypes.bf16)
    k = torch.randn(2, 70, 2, 80, device=q.device, dtype=q.dtype)
    v = torch.randn(2, 70, 2, 48, device=q.device, dtype=q.dtype)
    scale = 80**-0.5

    def call(q, k, v, out):
        return aiter.mha_fwd(q, k, v, 0.0, scale, False, 7, 3, 0, True, False, out=out)

    ref, ref_lse = run_torch_batch(q, k, v, scale, False, True, None, (7, 3))
    for fn in (call, torch.compile(call, fullgraph=True)):
        storage = q.new_full((2, 33, 6, 49), torch.nan)
        out = storage[..., 1:]
        result, lse, rand, state = fn(q, k, v, out)
        assert result.data_ptr() == out.data_ptr() and storage[..., 0].isnan().all()
        assert state.shape == (2,) and state.dtype == torch.int64 and rand.numel() == 0
        assert checkAllclose(ref, result.float(), rtol=2e-2, atol=1e-2) == 0
        assert checkAllclose(ref_lse, lse, rtol=1e-3, atol=1e-3) == 0
    # Direct dropout backward must replay the returned state without a mask tensor.
    gen = torch.Generator(device=q.device).manual_seed(121)
    y, lse, rand, state = aiter.mha_fwd(
        q, k, v, 0.25, scale, False, -1, -1, 0, True, True, gen=gen
    )
    gen.manual_seed(121)
    again, _, empty, replay = aiter.mha_fwd(
        q, k, v, 0.25, scale, False, -1, -1, 0, True, False, gen=gen
    )
    assert torch.equal(state, replay) and torch.equal(again, y) and empty.numel() == 0
    dout = torch.randn_like(y)
    actual = aiter.mha_bwd(
        dout, q, k, v, y, lse, 0.25, scale, False, -1, -1, True, rng_state=state
    )
    inputs = [x.float().requires_grad_() for x in (q, k, v)]
    ref = run_torch_batch(*inputs, scale, False, False, None, (-1, -1), 0.25, rand)
    ref.backward(dout.float())
    for x, g in zip(inputs, actual[:3]):
        assert checkAllclose(x.grad, g.float(), rtol=2e-2, atol=1e-2) == 0


def check_dense_graph_replay():
    """Cached kernels must use the current device and advance RNG on replay."""

    def replay():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q, k, v = torch.randn(3, 2, 129, 4, 72, device="cuda", dtype=dtypes.bf16)

            options = {"dropout_p": 0.25, "return_attn_probs": True}
            flash_attn_func(q, k, v, **options)  # Compile before capture.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out, rand = flash_attn_func(q, k, v, **options)
            graph.replay()
            first = rand.clone()
            graph.replay()
            assert not torch.equal(first, rand)
            ref = run_torch_batch(
                q, k, v, 72**-0.5, False, False, None, (-1, -1), 0.25, rand
            )
            assert checkAllclose(ref, out.float(), rtol=2e-2, atol=1e-2) == 0

    replay()
    if torch.cuda.device_count() > 1:
        with torch.cuda.device(
            (torch.cuda.current_device() + 1) % torch.cuda.device_count()
        ):
            replay()
        replay()


def check_dense_inference():
    cases = [
        # Sq, Sk, query/KV heads, D, dtype, causal, LSE, dropout, input layout.
        (1, 777, 8, 1, 128, dtypes.bf16, False, True, 0.0, "bshd"),
        (32, 512, 8, 8, 64, dtypes.bf16, False, False, 0.0, "bshd"),
        (128, 513, 6, 2, 128, dtypes.bf16, False, True, 0.0, "bhsd"),
        (256, 256, 8, 8, 64, dtypes.bf16, False, False, 0.0, "qkv"),
        (193, 319, 8, 2, 72, dtypes.bf16, False, True, 0.25, "bshd"),
        (513, 257, 6, 2, 96, dtypes.bf16, True, True, 0.0, "bshd"),
        (255, 255, 8, 8, 128, dtypes.fp16, False, False, 0.0, "qkv"),
        (257, 513, 6, 1, 192, dtypes.bf16, False, True, 0.0, "bshd"),
        (129, 257, 6, 2, 256, dtypes.bf16, False, True, 0.0, "bshd"),
        (2048, 2048, 16, 16, 256, dtypes.bf16, False, False, 0.0, "bshd"),
    ]
    with (
        patch.object(mha, "ENABLE_CK", True),
        patch.dict(
            os.environ,
            {
                "AITER_ENABLE_FMHA_OPUS": "0",
                "AITER_FORCE_FLYDSL_MHA_FWD": "0",
            },
        ),
    ):
        check_dense_routing()
        with (
            patch.object(
                mha, "_mha_fwd_ck", side_effect=AssertionError("unexpected CK forward")
            ),
            patch.object(
                mha, "_mha_bwd_ck", side_effect=AssertionError("unexpected CK backward")
            ),
        ):
            check_dense_auto_dispatch()
            check_dense_fp8_dispatch()
            check_dense_fast_paths()
            check_dense_long_forward()
            check_dense_graph_replay()
            check_dense_vector_inputs()
            check_dense_fp8_cast()
            check_dense_fp8_mfma()
            check_dense_tiled_backward()
            check_direct_dense()
            check_dense_training(alibi=False, compiled=True)
            check_dense_training(alibi=True, compiled=False)
        rows = [test_dense_inference(2, *case) for case in cases]
    summarize("Dense forward on gfx950", rows)


def main():
    arch = get_gfx_runtime()
    if arch not in SUPPORTED_GFX:
        aiter.logger.warning("FlyDSL FMHA forward unsupported on %s; skipping", arch)
        return
    if arch == "gfx950":
        check_dense_inference()
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL FMHA forward-prefill unit test & perf sweep (gfx1250).",
    )
    _DEFAULT_DTYPES = [
        dtypes.bf16,
        dtypes.fp16,
        torch.float8_e5m2,
        torch.float8_e4m3fn,
    ]
    parser.add_argument(
        "-dq",
        "--dtype-q",
        type=_one_dtype,
        nargs="*",
        default=_DEFAULT_DTYPES,
        help="Q element dtypes.\n        e.g.: -dq bf16 fp8",
    )
    parser.add_argument(
        "-dkv",
        "--dtype-kv",
        type=_one_dtype,
        nargs="*",
        default=None,
        help=(
            "KV element dtypes (V follows K); defaults to --dtype-q.\n"
            "        Swept as the PRODUCT with --dtype-q, so pairs the backend\n"
            "        declines (today, q != kv) are dropped with a log line.\n"
            "        e.g.: -dq fp8 -dkv bf8"
        ),
    )
    parser.add_argument(
        "-l",
        "--layout",
        type=str,
        nargs="*",
        choices=["thd", "bshd", "paged"],
        default=["thd", "bshd", "paged"],
        help="Layouts to sweep.\n        e.g.: -l thd",
    )
    parser.add_argument(
        "-p",
        "--page-size",
        type=int,
        nargs="*",
        default=[1, 16, 1024],
        help="KV cache page sizes, for -l paged.\n        e.g.: -p 16",
    )
    parser.add_argument(
        "--descale",
        type=int,
        default=1,
        help="Also sweep per-tensor fp8 descales (8-bit dtypes only).\n"
        "        e.g.: --descale 0",
    )
    parser.add_argument(
        "-k",
        "--kernels",
        type=str,
        nargs="*",
        choices=KERNELS,
        default=["flydsl"],
        help="Kernels to time per thd case.\n        e.g.: -k flydsl triton",
    )
    parser.add_argument(
        "-s",
        "--d_qk_v",
        type=_str2d_qk_v,
        nargs="*",
        default=[],
        help="(d_qk, d_v) for both suites. Empty (the default) runs every supported\n"
        f"        pair.\n        Supported: {SUPPORTED_D_QK_V}.\n        e.g.: -s 192,128",
    )
    parser.add_argument(
        "-c",
        "--causal",
        type=int,
        nargs="*",
        choices=[0, 1],
        default=[0, 1],
        help="Causal masking.\n        e.g.: -c 1",
    )
    parser.add_argument(
        "-e",
        "--return_lse",
        type=int,
        nargs="*",
        choices=[0, 1],
        default=[0, 1],
        help="Return log-sum-exp.\n        e.g.: -e 0",
    )
    parser.add_argument(
        "-n",
        "--sink",
        type=int,
        nargs="*",
        choices=[0, 1],
        default=[0, 1],
        help="Attention sink.\n        e.g.: -n 1",
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        nargs="*",
        default=None,
        help="Batch size. With -nh/-sq/-sk, replaces the built-in shape lists.\n"
        "        e.g.: -b 1 2 4",
    )
    parser.add_argument(
        "-nh",
        "--nheads",
        type=int,
        nargs="*",
        default=None,
        help="Number of query heads.\n        e.g.: -nh 8 32",
    )
    parser.add_argument(
        "-nhkv",
        "--nheads_kv",
        type=int,
        nargs="*",
        default=None,
        help="Number of key/value heads (GQA); must divide --nheads.\n"
        "        Defaults to --nheads (plain MHA).\n        e.g.: -nhkv 1 2",
    )
    parser.add_argument(
        "-sq",
        "--seqlen_q",
        type=int,
        nargs="*",
        default=None,
        help="Query sequence length.\n        e.g.: -sq 128 512",
    )
    parser.add_argument(
        "-sk",
        "--seqlen_k",
        type=int,
        nargs="*",
        default=None,
        help="Key sequence length.\n        e.g.: -sk 512 2048",
    )
    parser.add_argument(
        "--rand-seqlens",
        type=int,
        default=0,
        metavar="N",
        help="Draw N random per-batch thd seqlen sets per shape combo instead of\n"
        "        a uniform one (sq_i <= sk_i). Needs -b/-nh/-sq/-sk. 0 = off.\n"
        "        e.g.: --rand-seqlens 4",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for --rand-seqlens and --max-cases sampling.\n        e.g.: --seed 7",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=256,
        help="Cap each layout's sweep at N cases, sampled at random from the full\n"
        "        cross product (0 = no cap).\n        e.g.: --max-cases 0",
    )
    parser.add_argument(
        "-w",
        "--window",
        type=_str2window,
        nargs="*",
        default=[(-1, -1)],
        help="Sliding-window (left,right) bounds; 'i' = infinite on that side.\n"
        "        ('i' rather than -1: argparse reads a leading -1 as a flag.)\n"
        "        e.g.: -w i,i 64,64 128,0 256,i i,256",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Restore a converged timing loop (101 iters / 2 warmup) so the us and\n"
        "        TFLOPS columns mean something. Off by default -- a correctness sweep\n"
        "        pays for the compile and the allclose only.\n"
        "        e.g.: --bench",
    )
    args = parser.parse_args()

    if args.bench:
        global _ITERS, _WARMUP
        _ITERS, _WARMUP = 101, 2

    causals = [bool(c) for c in args.causal]
    lses = [bool(e) for e in args.return_lse]
    sinks = [bool(n) for n in args.sink]
    windows = [tuple(w) for w in args.window]
    check_routing_declines()
    thd_shapes, bshd_shapes = _shape_lists(args)
    # No -s: run every pair the kernel serves. With -b/-nh/-sq/-sk also unset that is
    # the full default sweep CI runs; any explicit flag narrows only what it names.
    d_qk_v = args.d_qk_v or SUPPORTED_D_QK_V
    case_rng = random.Random(args.seed)

    def _sample(axes, label):
        """One sweep's product, randomly thinned to --max-cases.

        The axes multiply fast, so sample the product rather than trim an axis: every
        combination stays reachable, and a different --seed walks a different slice of
        it. The sample is drawn over product INDICES -- materializing millions of tuples
        to keep a few hundred costs hundreds of MB on a partial-axis run. Every sweep
        goes through here, so --max-cases bounds the run as a whole."""
        total = math.prod(len(a) for a in axes)
        if not args.max_cases or total <= args.max_cases:
            return list(itertools.product(*axes))
        aiter.logger.info(
            "%s: sampling %d of %d cases (--seed %d; --max-cases 0 runs all)",
            label,
            args.max_cases,
            total,
            args.seed,
        )
        picked = []
        for idx in case_rng.sample(range(total), args.max_cases):
            combo = []
            for a in reversed(axes):
                idx, j = divmod(idx, len(a))
                combo.append(a[j])
            picked.append(tuple(reversed(combo)))
        return picked

    def _cases(hdims, shapes, label):
        """One layout's sweep. ``_flydsl_serves`` depends only on the hdim axis, so
        filtering it up front leaves the index space exact."""
        return _sample(
            [
                [h for h in hdims if _flydsl_serves(*h)],
                shapes,
                served_dtypes,
                causals,
                lses,
                sinks,
                windows,
            ],
            label,
        )

    requested_dtypes = list(
        itertools.product(args.dtype_q, args.dtype_kv or args.dtype_q)
    )
    served_dtypes = [d for d in requested_dtypes if _backend_serves_dtypes(*d)]
    for d in requested_dtypes:
        if d not in served_dtypes:
            aiter.logger.info(
                "skipping dtype pair q=%s kv=%s: declined by the backend", *d
            )
    if not served_dtypes:
        raise SystemExit("no requested dtype pair is served by the backend")

    # Descales are a8w8-only (a16w16 has none), so this sweep takes just the 8-bit
    # pairs and runs regardless of layout -- the kernel path is the thd one.
    _b8_dtypes = [d for d in served_dtypes if d[0] in _B8_TORCH or d[1] in _B8_TORCH]
    if args.descale and _b8_dtypes:
        rows = []
        for (d_qk, d_v), shape, dtype, causal in _sample(
            [
                [h for h in d_qk_v if _flydsl_serves(*h)],
                thd_shapes,
                _b8_dtypes,
                causals,
            ],
            "fp8 descale",
        ):
            seqs_q, seqs_k, H_q, H_kv = shape
            rows.append(
                test_flydsl_mha_fwd_descale(
                    seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, dtype, causal
                )
            )
        summarize("FlyDSL FMHA prefill fp8 descale summary", rows)

        if "paged" in args.layout:
            rows = []
            for (d_qk, d_v), shape, dtype, page_size, causal in _sample(
                [
                    [h for h in d_qk_v if _flydsl_serves(*h)],
                    thd_shapes,
                    _b8_dtypes,
                    args.page_size,
                    causals,
                ],
                "paged fp8 descale",
            ):
                seqs_q, seqs_k, H_q, H_kv = shape
                rows.append(
                    test_flydsl_mha_fwd_paged_descale(
                        seqs_q, seqs_k, H_q, H_kv, d_qk, d_v, page_size, dtype, causal
                    )
                )
            summarize("FlyDSL FMHA prefill paged fp8 descale summary", rows)

    if "thd" in args.layout:
        rows = []
        for (d_qk, d_v), shape, dtype, causal, lse, sink, window in _cases(
            d_qk_v, thd_shapes, "thd"
        ):
            seqs_q, seqs_k, H_q, H_kv = shape
            rows.append(
                test_flydsl_mha_fwd_varlen(
                    seqs_q,
                    seqs_k,
                    H_q,
                    H_kv,
                    d_qk,
                    d_v,
                    dtype,
                    causal,
                    lse,
                    sink,
                    window,
                    tuple(args.kernels),
                )
            )
        summarize("FlyDSL FMHA prefill thd summary", rows)

    if "paged" in args.layout:
        # q and kv share one dtype here, so only the matched pairs of the sweep apply
        paged_dtypes = [d for d in served_dtypes if d[0] == d[1]]
        rows = []
        for (
            (d_qk, d_v),
            shape,
            dtype,
            page_size,
            causal,
            lse,
            sink,
            window,
        ) in _sample(
            [
                [h for h in d_qk_v if _flydsl_serves(*h)],
                thd_shapes,
                paged_dtypes,
                args.page_size,
                causals,
                lses,
                sinks,
                windows,
            ],
            "paged",
        ):
            seqs_q, seqs_k, H_q, H_kv = shape
            rows.append(
                test_flydsl_mha_fwd_paged(
                    seqs_q,
                    seqs_k,
                    H_q,
                    H_kv,
                    d_qk,
                    d_v,
                    page_size,
                    dtype[0],
                    causal,
                    lse,
                    sink,
                    window,
                )
            )
        summarize("FlyDSL FMHA prefill paged summary", rows)

    if "bshd" in args.layout:
        rows = []
        for (d_qk, d_v), shape, dtype, causal, lse, sink, window in _cases(
            d_qk_v, bshd_shapes, "bshd"
        ):
            B, sq, sk, H_q, H_kv = shape
            rows.append(
                test_flydsl_mha_fwd_batch(
                    B,
                    sq,
                    sk,
                    H_q,
                    H_kv,
                    d_qk,
                    d_v,
                    dtype,
                    causal,
                    lse,
                    sink,
                    window,
                )
            )
        summarize("FlyDSL FMHA prefill bshd summary", rows)


if __name__ == "__main__":
    main()
