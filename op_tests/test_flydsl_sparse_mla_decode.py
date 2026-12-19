# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 fp8_ds_mla Split-K decode against an independent FP64 reference."""

import argparse
import itertools
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pandas as pd
import pytest
import torch
from flydsl.utils import env
from torch._subclasses.fake_tensor import FakeTensorMode

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import (
    flydsl_sparse_mla_decode_fp8ds as decode,
)
from aiter.ops.flydsl import (
    flydsl_sparse_mla_decode_fp8ds_supported as supported,
)
from aiter.ops.flydsl import (
    flydsl_sparse_mla_decode_fp8ds_warmup as warmup,
)
from aiter.ops.flydsl import sparse_mla_decode
from aiter.test_common import benchmark, checkAllclose, run_perftest

_HEADS = (12, 16, 32, 64, 96, 128)
_ARCHS = ("gfx1250", "gfx1250-strict")
_SCALE = 576**-0.5
_RECORD_BYTES = 656
_STAGE0 = ((12, 2048), (96, 256), (16, 2048), (128, 2048))


def _cache(n, gen):
    if n > 32768:
        out = torch.empty((n, _RECORD_BYTES), dtype=torch.uint8, device="cuda")
        for start in range(0, n, 32768):
            end = min(start + 32768, n)
            out[start:end] = _cache(end - start, gen)
        return out
    latent = (torch.randn(n, 512, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    scale = torch.exp2(
        torch.randint(-5, 2, (n, 4), device="cuda", generator=gen).float()
    )
    rope = (torch.randn(n, 64, device="cuda", generator=gen) * 0.5).bfloat16()
    return torch.cat(
        (latent.view(torch.uint8), scale.view(torch.uint8), rope.view(torch.uint8)),
        dim=1,
    )


def _require(cond, detail):
    if not cond:
        raise AssertionError(detail)


def _q(tokens, heads, gen, gain=1.0):
    return (
        torch.randn(tokens, heads, 576, device="cuda", generator=gen) * gain
    ).bfloat16()


def run_torch(q, kv, indices, lengths=None, softmax_scale=_SCALE):
    raw = kv.reshape(-1, _RECORD_BYTES)
    valid = indices >= 0
    if lengths is not None:
        valid &= torch.arange(indices.shape[1], device=q.device) < lengths[:, None]
    ids = torch.where(valid, indices.long(), 0)
    if raw.shape[0] > 0 and ids.numel() > 0 and raw.shape[0] > ids.numel():
        uniq, inv = torch.unique(ids, return_inverse=True)
        raw = raw[uniq]
        ids = inv
    latent = (
        raw[:, :512]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .double()
        .view(-1, 4, 128)
    )
    scale = raw[:, 512:528].contiguous().view(torch.float32).double()
    rope = raw[:, 528:].contiguous().view(torch.bfloat16).double()
    value = (latent * scale[..., None]).flatten(1)
    key = torch.cat((value, rope), dim=1)
    scores = (q.double() @ key[ids].transpose(1, 2)) * softmax_scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    lse = scores.logsumexp(dim=-1)
    if scores.shape[-1] == 0:
        return scores @ value[ids], lse
    row_max = scores.max(dim=-1, keepdim=True).values
    shifted = scores - torch.where(torch.isfinite(row_max), row_max, 0.0)
    exp_scores = shifted.exp().masked_fill(~valid[:, None, :], 0.0)
    weights = exp_scores / exp_scores.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return weights @ value[ids], lse


def _check(got, ref, name, return_lse=True):
    out, lse = got
    ref_out, ref_lse = ref
    err = checkAllclose(ref_out.float(), out.float(), rtol=2e-2, atol=1e-3, msg=name)
    _require(err == 0, (name, err))
    live = torch.isfinite(ref_lse)
    _require(torch.equal(out[~live], torch.zeros_like(out[~live])), name)
    if live.any():
        # A mean over the batch can hide one wrong head or query row.
        delta = (out.double() - ref_out)[live].norm(dim=-1)
        ref_norm = ref_out[live].norm(dim=-1)
        denom = torch.where(ref_norm > 0, ref_norm, torch.ones_like(ref_norm))
        rel = delta / denom
        _require(rel.max() < 1e-2, (name, rel.max().item()))
    if return_lse:
        _require(torch.isneginf(lse[~live]).all(), name)
        err_lse = checkAllclose(
            ref_lse.float(), lse, rtol=1e-4, atol=1e-3, msg=f"{name} LSE"
        )
        _require(err_lse == 0, (name, err_lse))
    else:
        _require(lse is None, name)
    return err


def _equal(a, b):
    _require(torch.equal(a[0], b[0]), "decode outputs differ")
    _require(
        a[1] is None and b[1] is None or torch.equal(a[1], b[1]), "decode LSE differs"
    )


def _accuracy(heads, gen):
    tokens, width = 5, 197
    q = _q(tokens, heads, gen, gain=4.0)
    kv = _cache(257, gen).unsqueeze(1)
    dense = torch.randint(
        0, 257, (tokens, width), device="cuda", dtype=torch.int32, generator=gen
    )
    dense[1] = -1
    dense[2, 64:128] = -1  # an entire skipped tile between two live tiles
    dense[2, 8:16] = -1
    lens = torch.tensor([0, width, width, 65, 1], dtype=torch.int64, device="cuda")
    iptr = torch.cat((lens.new_zeros(1), lens.cumsum(0)))
    csr = dense[torch.arange(width, device="cuda") < lens[:, None]]
    padded = dense.masked_fill(torch.arange(width, device="cuda") >= lens[:, None], -1)
    full_iptr = torch.arange(tokens + 1, dtype=torch.int32, device="cuda") * width
    # Leave valid garbage beyond topk_length to catch kernels ignoring the length.
    ref = run_torch(q, kv, dense, lens)
    for splits, return_lse in itertools.product((1, 2, 4, 16, None), (False, True)):
        opts = {"num_splits": splits, "return_lse": return_lse}
        via_len = decode(q, kv, indices=dense, topk_length=lens, **opts)
        via_csr = decode(q, kv, iptr, csr, **opts)
        _check(via_len, ref, f"H={heads}, splits={splits}, dense_len", return_lse)
        if splits is not None:  # CSR auto uses mean, dense auto uses width.
            _equal(via_csr, via_len)
        else:
            _check(via_csr, ref, f"H={heads}, auto, CSR", return_lse)
        via_dense = decode(q, kv, indices=padded, **opts)
        via_padded_csr = decode(q, kv, full_iptr, padded.flatten(), **opts)
        _check(via_dense, ref, f"H={heads}, splits={splits}, dense", return_lse)
        _equal(via_dense, via_padded_csr)


def _head_groups_accuracy(heads, gen):
    width = 256 if heads == 96 else 2048
    q, kv = _q(1, heads, gen), _cache(257, gen)
    slots = torch.randint(
        0, len(kv), (1, width), dtype=torch.int32, device=q.device, generator=gen
    )
    slots[:, 64:128] = -1
    iptr = torch.tensor([0, width], dtype=slots.dtype, device=q.device)
    ref = run_torch(q, kv, slots)
    for splits, lse in itertools.product((1, 32, None), (False, True)):
        opts = {"num_splits": splits, "return_lse": lse}
        csr = decode(q, kv, iptr, slots.flatten(), **opts)
        dense = decode(q, kv, indices=slots, **opts)
        dense_len = decode(q, kv, indices=slots, topk_length=iptr[1:], **opts)
        _check(csr, ref, f"B=1, H={heads}, S={splits}", lse)
        _equal(csr, dense)
        _equal(csr, dense_len)


def _head_groups_empty(gen):
    q, kv = _q(1, 128, gen), _cache(1, gen)
    iptr = torch.zeros(2, dtype=torch.int32, device=q.device)
    slots = torch.zeros((1, 256), dtype=torch.int32, device=q.device)
    for splits in (1, 4):
        opts = {"num_splits": splits, "return_lse": True}
        out, lse = decode(q, kv, iptr, slots.flatten()[:0], **opts)
        _require(torch.equal(out, torch.zeros_like(out)), "empty rows must be zero")
        _require(
            torch.isneginf(lse).all(), "empty rows must have negative-infinite LSE"
        )
        _equal((out, lse), decode(q, kv, indices=slots, topk_length=iptr[:1], **opts))


def _head_groups_strided_graph(gen):
    q = torch.empty((1, 128, 580), dtype=torch.bfloat16, device="cuda")[..., 2:578]
    q.copy_(_q(1, 128, gen))
    kv = _cache(257, gen)
    slots = torch.randint(
        0, len(kv), (1, 256), dtype=torch.int64, device=q.device, generator=gen
    )
    iptr = torch.tensor([0, slots.numel()], dtype=slots.dtype, device=q.device)
    storage = torch.full((2, 1, 128, 516), float("nan"), dtype=q.dtype, device=q.device)
    csr_out, dense_out = storage[..., 2:514].unbind(0)
    opts = {"num_splits": 4, "return_lse": True}
    warmup(
        heads=(128,),
        index_modes=("csr", "dense"),
        has_invalid=(True,),
        num_splits=(4,),
        return_lse=(True,),
        index_dtypes=((torch.int64, torch.int64),),
    )
    graph = torch.cuda.CUDAGraph()
    with (
        patch(
            "flydsl.compiler.compile", side_effect=AssertionError("JIT during capture")
        ),
        torch.cuda.graph(graph),
    ):
        csr = decode(q, kv, iptr, slots.flatten(), out=csr_out, **opts)
        dense = decode(q, kv, indices=slots, out=dense_out, **opts)
    for _ in range(2):
        q.copy_(_q(1, 128, gen))
        slots[0, 4] = (slots[0, 4] + 1) % len(kv)
        graph.replay()
        _check(csr, run_torch(q, kv, slots), "B=1, H=128, strided graph replay")
        _equal(csr, dense)
    _require(
        storage[..., :2].isnan().all() and storage[..., 514:].isnan().all(),
        "strided output overwrote guard columns",
    )

    # B>1 short-K auto-dispatch routes H=96 to H=16 head groups with S=1.
    q4 = torch.empty((4, 96, 580), dtype=torch.bfloat16, device="cuda")[..., 2:578]
    q4.copy_(_q(4, 96, gen))
    slots4 = torch.randint(
        0, len(kv), (4, 128), dtype=torch.int32, device=q4.device, generator=gen
    )
    slots4[1, 64:] = -1
    iptr4 = torch.arange(5, dtype=torch.int32, device=q4.device) * 128
    storage4 = torch.full(
        (2, 4, 96, 516), float("nan"), dtype=q4.dtype, device=q4.device
    )
    csr4_out, dense4_out = storage4[..., 2:514].unbind(0)
    warmup(
        heads=(96,),
        index_modes=("csr", "dense"),
        has_invalid=(True,),
        num_splits=(1,),
        return_lse=(True,),
        index_dtypes=((torch.int32, torch.int32),),
    )
    graph4 = torch.cuda.CUDAGraph()
    with (
        patch(
            "flydsl.compiler.compile", side_effect=AssertionError("JIT during capture")
        ),
        torch.cuda.graph(graph4),
    ):
        csr4 = decode(q4, kv, iptr4, slots4.flatten(), out=csr4_out, return_lse=True)
        dense4 = decode(q4, kv, indices=slots4, out=dense4_out, return_lse=True)
    for _ in range(2):
        q4.copy_(_q(4, 96, gen))
        slots4[0, 3] = (slots4[0, 3] + 1) % len(kv)
        graph4.replay()
        _check(csr4, run_torch(q4, kv, slots4), "B=4, H=96, short-K grouped graph")
        _equal(csr4, dense4)
    _require(
        storage4[..., :2].isnan().all() and storage4[..., 514:].isnan().all(),
        "split-K graph overwrote guard columns",
    )


def _high_scale_splitk():
    q = torch.zeros((1, 12, 576), dtype=torch.bfloat16, device="cuda")
    q[..., 512] = 1
    kv = torch.zeros((2, _RECORD_BYTES), dtype=torch.uint8, device=q.device)
    kv[1, :512] = 0x38  # OCP E4M3 encodes 1.0.
    kv[:, 512:528].view(torch.float32).fill_(1.0)
    kv[:, 528:].view(torch.bfloat16)[:, 0] = 1
    indices = torch.zeros((1, 65), dtype=torch.int32, device=q.device)
    indices[0, -1] = 1
    # Equal large scores across a 64-key split and a 1-key split.
    for scale in (1e9, 1e16):
        opts = {"softmax_scale": scale}
        ref = run_torch(q, kv, indices, **opts)
        torch.testing.assert_close(ref[0], torch.full_like(ref[0], 1 / 65))
        got = decode(q, kv, indices=indices, num_splits=2, return_lse=True, **opts)
        _check(got, ref, f"scale={scale:g} split-K (1/65, not 1/2)")

    q.zero_()
    kv = torch.zeros((1, _RECORD_BYTES), dtype=torch.uint8, device=q.device)
    kv[:, :512] = 0x78  # OCP E4M3 encodes 256.0.
    kv[:, 512:528].view(torch.float32).fill_(2.0**113)
    indices = torch.zeros((1, 128), dtype=torch.int32, device=q.device)
    got = decode(q, kv, indices=indices, num_splits=2, return_lse=True)
    _require(
        torch.equal(got[0], torch.full_like(got[0], 2.0**121)),
        "split-K must preserve the high-scale value",
    )
    _check(got, run_torch(q, kv, indices), "split-K numerator overflow")

    q[..., 512] = 1
    kv = torch.zeros((2, _RECORD_BYTES), dtype=torch.uint8, device=q.device)
    kv[0, :512] = 0x38  # OCP E4M3 encodes 1.0.
    kv[0, 512:528].view(torch.float32).fill_(2.0**30)
    kv[1, 512:528].view(torch.float32).fill_(1.0)
    kv[1, 528:].view(torch.bfloat16)[0] = 30
    scale = math.log(2.0)
    for a, b in ((0, 1), (1, 0)):
        idx = torch.tensor([[a] * 64 + [b] * 64], dtype=torch.int32, device=q.device)
        got = decode(
            q, kv, indices=idx, num_splits=2, return_lse=True, softmax_scale=scale
        )
        _require(torch.equal(got[0], torch.ones_like(got[0])), (a, b))
        _check(
            got,
            run_torch(q, kv, idx, softmax_scale=scale),
            f"split-K small weight ({a}, {b})",
        )

    q = torch.zeros((1, 12, 576), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((3, _RECORD_BYTES), dtype=torch.uint8, device=q.device)
    kv[0, :512] = 0x5F  # OCP E4M3 encodes 30.0.
    kv[1, :512] = 0xCA  # OCP E4M3 encodes -5.0.
    kv[2, :512] = 0x50  # OCP E4M3 encodes 8.0.
    kv[:2, 512:528].view(torch.float32).fill_(2.0**24)
    kv[2, 512:528].view(torch.float32).fill_(1.0)
    idx = torch.tensor(
        [[0] + [-1] * 63 + [1] * 6 + [-1] * 58 + [2]],
        dtype=torch.int32,
        device=q.device,
    )
    got = decode(q, kv, indices=idx, num_splits=3, return_lse=True)
    _require(
        torch.equal(got[0], torch.ones_like(got[0])),
        "three-split cancellation must leave the unit contribution",
    )
    _check(got, run_torch(q, kv, idx), "split-K signed 3-split cancellation")


def _reducer_splits_and_holes(gen):
    kv = _cache(257, gen)
    split_counts = (2, 3, 5, 6, 7, 8, 11, 16, 17, 31, 32, 33, 64)
    for tokens, heads in ((1, 12), (8, 64)):
        q = _q(tokens, heads, gen)
        for splits in split_counts:
            # Every split gets a live tile, including the partial last tile.
            indices = torch.randint(
                0,
                len(kv),
                (tokens, 64 * (splits - 1) + 1),
                device=q.device,
                dtype=torch.int32,
                generator=gen,
            )
            ref = run_torch(q, kv, indices)
            for lse in (False, True):
                got = decode(q, kv, indices=indices, num_splits=splits, return_lse=lse)
                _check(got, ref, f"B={tokens}, H={heads}, S={splits}", lse)

    for tokens, heads in ((1, 12), (4, 64)):
        q = _q(tokens, heads, gen)
        indices = torch.randint(
            0,
            len(kv),
            (tokens, 32 * 64),
            device=q.device,
            dtype=torch.int32,
            generator=gen,
        )
        storage = torch.full(
            (heads, tokens, 516), float("nan"), dtype=q.dtype, device=q.device
        )
        out = storage.transpose(0, 1)[..., 2:514]
        for name, hole in (
            ("dense", slice(0, 0)),
            ("only split 31", slice(0, 31 * 64)),
            ("first split empty", slice(0, 64)),
            ("middle splits empty", slice(12 * 64, 19 * 64)),
            ("all splits empty", slice(None)),
        ):
            slots = indices.clone()
            slots[:, hole] = -1
            out.fill_(float("nan"))
            got = decode(q, kv, indices=slots, num_splits=32, return_lse=True, out=out)
            _require(got[0] is out, "decode did not reuse the output buffer")
            _check(got, run_torch(q, kv, slots), f"B={tokens}, H={heads}, {name}")
        _require(
            storage[..., :2].isnan().all() and storage[..., 514:].isnan().all(),
            "strided output overwrote guard columns",
        )

    cu_num = sparse_mla_decode._device_cu_num(torch.cuda.current_device())
    for variant, tokens in (("fast_small", 1), ("fast", (cu_num + 11) // 12)):
        q = _q(tokens, 12, gen)
        out = torch.empty((tokens, 12, 512), device=q.device, dtype=q.dtype)
        for splits in (2, 3):
            slots = torch.arange(64 * splits, device=q.device, dtype=torch.int32)
            for mask in range(1 << splits):
                live = (mask >> (slots // 64)) & 1
                indices = torch.where(live.bool(), slots, -1).expand(tokens, -1)
                out.fill_(float("nan"))
                got = decode(
                    q, kv, indices=indices, num_splits=splits, return_lse=True, out=out
                )
                _check(
                    got,
                    run_torch(q, kv, indices),
                    f"{variant} S={splits}, mask={mask:#b}",
                )

    po = torch.full((1, 33, 1, 512), float("nan"), device="cuda", dtype=torch.float32)
    pl = torch.zeros((1, 33, 1, 2), device=po.device, dtype=torch.float32)
    # Slot 0 has ds == 0; slot 1 has ds > 0 but exp2(-1024) underflows.
    pl[:, (1, 31), :, 1] = 1
    po[:, 31] = 3
    out = torch.empty((1, 1, 512), device=po.device, dtype=torch.bfloat16)
    lse_out = torch.empty((1, 1), device=po.device, dtype=torch.float32)
    args = tuple(map(sparse_mla_decode.ptr_arg, (po, pl, out, lse_out)))
    stream = torch.cuda.current_stream()
    for variant, splits in (("fast", 32), ("fast_small", 32), ("general", 33)):
        reduce = sparse_mla_decode.build_sparse_mla_decode_reduce_module(True, variant)
        pl[:, 1, :, 0] = -1024
        sparse_mla_decode._run_compiled(reduce, *args, 1, 1, splits, 512, 512, stream)
        _require(torch.equal(out, torch.full_like(out, 3)), variant)
        _require(torch.equal(lse_out, torch.zeros_like(lse_out)), variant)
        # Give the poisoned slot positive weight to prove NaNs are observable.
        pl[:, 1, :, 0] = 0
        sparse_mla_decode._run_compiled(reduce, *args, 1, 1, splits, 512, 512, stream)
        _require(out.isnan().all(), variant)


def _empty(gen):
    q = _q(2, 12, gen)
    kv = torch.empty((0, _RECORD_BYTES), dtype=torch.uint8, device="cuda")
    ids = torch.empty(0, dtype=torch.int32, device="cuda")
    iptr = torch.zeros(3, dtype=torch.int32, device="cuda")
    for splits in (1, 4):
        out, lse = decode(q, kv, iptr, ids, num_splits=splits, return_lse=True)
        _require(torch.equal(out, torch.zeros_like(out)), "empty rows must be zero")
        _require(
            torch.isneginf(lse).all(), "empty rows must have negative-infinite LSE"
        )
        _equal(
            (out, lse),
            decode(
                q, kv, indices=ids.reshape(2, 0), num_splits=splits, return_lse=True
            ),
        )
    out, lse = decode(q[:0], kv, iptr[:1], ids, num_splits=16, return_lse=True)
    _require(
        out.shape == (0, 12, 512) and lse.shape == (0, 12),
        "zero-token output or LSE shape",
    )
    empty_out = torch.empty((0, 12, 512), dtype=q.dtype, device=q.device)
    with patch.object(sparse_mla_decode, "_run_compiled") as run:
        got_out, got_lse = decode(
            q[:0],
            kv,
            indices=ids.reshape(0, 8),
            out=empty_out,
            num_splits=4,
            return_lse=False,
        )
    _require(
        got_out is empty_out and got_lse is None and (run.call_count == 0),
        "zero-token call must return the supplied output without launching",
    )
    dense = torch.full((2, 129), -1, dtype=torch.int32, device="cuda")
    out, lse = decode(q, kv, indices=dense, num_splits=1, return_lse=True)
    _require(
        torch.equal(out, torch.zeros_like(out)) and torch.isneginf(lse).all(),
        "all-hole dense rows must give zero and negative-infinite LSE",
    )

    # Exact zero-valued live row (finite LSE, zero reference norm).
    zero_kv = torch.zeros((1, _RECORD_BYTES), dtype=torch.uint8, device="cuda")
    zero_kv[:, 512:528].view(torch.float32).fill_(1.0)
    zero_idx = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    for splits in (1, 2):
        got = decode(
            q[:1], zero_kv, indices=zero_idx, num_splits=splits, return_lse=True
        )
        _check(got, run_torch(q[:1], zero_kv, zero_idx), f"zero-norm live S={splits}")

    # Negative and out-of-range topk_length clamping + 4-D KV layout parity.
    kv4 = _cache(17, gen)
    slots = torch.randint(
        0, 17, (2, 8), dtype=torch.int32, device="cuda", generator=gen
    )
    clamped_lens = torch.tensor([-5, 99], dtype=torch.int32, device="cuda")
    ref_clamped = run_torch(q, kv4, slots, clamped_lens)
    got_2d = decode(
        q, kv4, indices=slots, topk_length=clamped_lens, num_splits=2, return_lse=True
    )
    got_4d = decode(
        q,
        kv4.view(17, 1, 1, _RECORD_BYTES),
        indices=slots,
        topk_length=clamped_lens,
        num_splits=2,
        return_lse=True,
    )
    _check(got_2d, ref_clamped, "clamped topk_length")
    _equal(got_2d, got_4d)


def _strided_and_graph(gen):
    q = torch.empty((32, 3, 580), dtype=torch.bfloat16, device="cuda").transpose(0, 1)[
        ..., 2:578
    ]
    q.copy_(_q(3, 32, gen))
    kv = _cache(193, gen).view(1, 193, _RECORD_BYTES)
    slots = torch.randint(
        0, 193, (3, 263), dtype=torch.int64, device="cuda", generator=gen
    )[:, 2::2]
    lens = torch.tensor(
        [128, 0, 17], dtype=torch.int64, device="cuda"
    ).repeat_interleave(2)[::2]
    storage = torch.full((32, 3, 518), float("nan"), dtype=q.dtype, device="cuda")
    out = storage.transpose(0, 1)[..., 2:516]
    flat = torch.full((slots.numel() * 2,), -1, dtype=torch.int64, device="cuda")[1::2]
    flat.copy_(slots.flatten())
    iptr = (torch.arange(4, device="cuda") * slots.shape[1]).repeat_interleave(2)[1::2]
    opts = {"num_splits": 4, "return_lse": True, "has_invalid": False}
    eager = decode(q, kv, iptr, flat, out=out, **opts)
    _require(eager[0] is out, "eager CSR did not reuse the output buffer")
    _check((out[..., :512], eager[1]), run_torch(q, kv, slots), "strided CSR")
    _require(
        storage[..., :2].isnan().all() and storage[..., 514:].isnan().all(),
        "strided output overwrote guard columns",
    )

    warmup(
        heads=(32,),
        index_modes=("dense_len",),
        num_splits=(4,),
        has_invalid=(False,),
        return_lse=(True,),
        index_dtypes=((torch.int64, torch.int64),),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = decode(
            q, kv, indices=slots, topk_length=lens, out=out, **opts
        )
    for _ in range(2):
        q.copy_(_q(3, 32, gen, gain=5.0))
        slots[0, 4] = (slots[0, 4] + 1) % 193
        graph.replay()
        _check(
            (graph_out[..., :512], graph_lse),
            run_torch(q, kv, slots, lens),
            "graph replay",
        )


def _past_4gib(gen):
    n = 129
    kv = _cache(n, gen)
    # Copy identical records both below and above the unsigned 32-bit byte boundary.
    first = 2**32 // _RECORD_BYTES - 32
    pool = torch.empty((first + n, _RECORD_BYTES), dtype=torch.uint8, device="cuda")
    pool[first:].copy_(kv)
    base_idx = torch.arange(n, dtype=torch.int32, device="cuda").view(1, n)
    for tokens, heads, splits in (
        (1, 12, 1),
        (1, 12, 4),
        (1, 128, 1),
        (1, 128, 4),
        (2, 128, 4),
    ):
        q = _q(tokens, heads, gen)
        idx = base_idx.expand(tokens, n).contiguous()
        opts = {"has_invalid": False, "num_splits": splits, "return_lse": True}
        small = decode(q, kv, indices=idx, **opts)
        _equal(small, decode(q, pool, indices=idx + first, **opts))
        _check(
            small,
            run_torch(q, kv, idx),
            f"past 4 GiB: B={tokens}, H={heads}, splits={splits}",
        )


def _assert_refused(q, kv, args=(), kwargs=None, reason=r".+"):
    kwargs = {} if kwargs is None else kwargs
    _require(not supported(q, kv, *args, **kwargs), "invalid call was supported")
    tracked = [
        t
        for t in (q, kv, *args, *kwargs.values())
        if torch.is_tensor(t) and t.layout == torch.strided
        # The overflow regressions use expanded indices with enormous logical extents.
        and t.numel() <= sparse_mla_decode._MAX_INDEX_ELEMS
    ]

    def as_bytes(t):
        return t.resolve_neg().resolve_conj().contiguous().reshape(-1).view(torch.uint8)

    snaps = [as_bytes(t).clone() for t in tracked]
    with patch.object(sparse_mla_decode, "_run_compiled") as run:
        with pytest.raises(
            ValueError,
            match=rf"^unsupported flydsl_sparse_mla_decode_fp8ds call: {reason}",
        ):
            decode(q, kv, *args, **kwargs)
        _require(run.call_count == 0, "refused call launched a kernel")
    for t, snap in zip(tracked, snaps):
        _require(torch.equal(as_bytes(t), snap), "refused call modified a tensor")


def _negative_predicate(gen):
    q, kv = _q(2, 12, gen), _cache(16, gen)
    idx = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    sentinel = torch.full((2, 12, 512), 7.5, dtype=q.dtype, device=q.device)
    _require(supported(q, kv, indices=idx), "valid dense inputs were refused")
    out = torch.empty((32, 3, 518), dtype=q.dtype, device=q.device).transpose(0, 1)[
        ..., 2:516
    ]
    _require(
        out.shape == (3, 32, 514) and out.stride() == (518, 1554, 1),
        "unexpected strided-output fixture layout",
    )
    _require(
        supported(_q(3, 32, gen), kv, indices=idx[:1].expand(3, -1), out=out),
        "disjoint transposed output was refused",
    )

    buf = torch.zeros((4, 12, 576), dtype=q.dtype, device=q.device)
    _require(
        supported(buf[::2], kv, indices=idx, out=buf[1::2, :, :512]),
        "interleaved disjoint views were refused",
    )
    buf = torch.zeros((2, 12, 1088), dtype=q.dtype, device=q.device)
    _require(
        supported(buf[:, :, :576], kv, indices=idx, out=buf[:, :, 576:]),
        "disjoint slices of the same allocation were refused",
    )
    buf = torch.zeros((3, 12, 576), dtype=q.dtype, device=q.device)
    _assert_refused(buf[:-1], kv, kwargs={"indices": idx, "out": buf[1:, :, :512]})
    out = torch.zeros((2, 12, 512), dtype=q.dtype, device=q.device)
    kv_alias = (
        out.view(torch.uint8).flatten()[: 16 * _RECORD_BYTES].view(16, _RECORD_BYTES)
    )
    _assert_refused(q, kv_alias, kwargs={"indices": idx, "out": out})

    iptr = torch.arange(3, dtype=torch.int64, device=q.device) * idx.shape[1]
    slots = idx.flatten().long()
    _require(supported(q, kv, iptr, slots), "valid CSR inputs were refused")
    _assert_refused(q, kv, args=(iptr, slots.to_sparse()))
    # A dtype view requires an aligned storage offset; slice the storage instead.
    byte_buf = torch.zeros(slots.numel() * 8 + 1, dtype=torch.uint8, device=q.device)
    misaligned = torch.empty(0, dtype=torch.int64, device=q.device).set_(
        byte_buf.untyped_storage()[1:], 0, slots.shape
    )
    _require(misaligned.data_ptr() % 8 != 0, "CSR misalignment fixture is aligned")
    _assert_refused(q, kv, args=(iptr, misaligned))
    q_mis = torch.zeros((2, 12, 578), dtype=q.dtype, device=q.device)[..., 1:577]
    out_mis = torch.zeros((2, 12, 514), dtype=q.dtype, device=q.device)[..., 1:513]
    out_guard_overlap = torch.zeros(
        12 * 512 + 2, dtype=q.dtype, device=q.device
    ).as_strided((1, 12, 514), (6144, 512, 1))
    _assert_refused(q[:1], kv, kwargs={"indices": idx[:1], "out": out_guard_overlap})
    # Lazy-negative views must be rejected before raw-pointer extraction.
    _assert_refused(torch._neg_view(q), kv, kwargs={"indices": idx, "out": sentinel})
    _assert_refused(
        q, kv, kwargs={"indices": torch._neg_view(idx + 1), "out": sentinel}
    )
    _assert_refused(q, kv, kwargs={"indices": idx, "out": torch._neg_view(sentinel)})
    _assert_refused(q, kv, args=(torch._neg_view(iptr), slots))
    _assert_refused(q, kv, args=(iptr, torch._neg_view(slots)))
    _assert_refused(
        q, kv, kwargs={"indices": idx, "topk_length": torch._neg_view(iptr[1:])}
    )
    # Empty KV allocation with guaranteed live dense slots (has_invalid=False).
    empty_kv = torch.empty((0, _RECORD_BYTES), dtype=torch.uint8, device=q.device)
    _assert_refused(
        q, empty_kv, kwargs={"indices": idx, "has_invalid": False, "out": sentinel}
    )

    for bad_q, bad_kv in (
        (q.cpu(), kv),
        (q.float(), kv),
        (q[:, :11], kv),
        (q[..., :-1], kv),
        (q[..., ::2], kv),
        (q_mis, kv),
        (q, kv[:, :655]),
        (q, torch.zeros((16, 657), dtype=torch.uint8, device="cuda")[:, 1:]),
    ):
        _assert_refused(bad_q, bad_kv, kwargs={"indices": idx})
    out_overlap = torch.zeros((1, 12, 512), dtype=q.dtype, device=q.device).as_strided(
        (2, 12, 512), (0, 512, 1)
    )
    for kwargs in (
        {"indices": idx.float(), "out": sentinel},
        {"indices": idx.flatten(), "out": sentinel},
        {"indices": idx[:1], "out": sentinel},
        {"indices": idx.cpu(), "out": sentinel},
        {"indices": idx, "topk_length": idx.flatten().float(), "out": sentinel},
        {"indices": idx, "topk_length": idx[0, :1], "out": sentinel},
        {"indices": idx, "num_splits": 0, "out": sentinel},
        {"indices": idx, "num_splits": 1025, "out": sentinel},
        {"indices": idx, "num_splits": True, "out": sentinel},
        {"indices": idx, "expected_topk": 0, "out": sentinel},
        {"indices": idx, "expected_topk": float("inf"), "out": sentinel},
        {"indices": idx, "expected_topk": True, "out": sentinel},
        {"indices": idx, "has_invalid": "False", "out": sentinel},
        {"indices": idx, "return_lse": "False", "out": sentinel},
        {"indices": idx, "out": q[..., :510]},
        {"indices": idx, "out": q.float()},
        {"indices": idx, "out": out_mis},
        {"indices": idx, "out": out_overlap},
        {"indices": idx, "softmax_scale": 1e38, "out": sentinel},
        {"indices": idx, "softmax_scale": float("nan"), "out": sentinel},
        {"indices": idx, "softmax_scale": True, "out": sentinel},
        {"indices": idx, "kv_indptr": idx.flatten(), "kv_indices": idx.flatten()},
        {"kv_indptr": idx[0], "kv_indices": idx.flatten()},
        {},
    ):
        _assert_refused(q, kv, kwargs=kwargs)

    _assert_refused(q, kv.cpu(), (iptr, slots), {"out": sentinel})
    _assert_refused(q, kv, (iptr, slots), {"out": sentinel.cpu()})
    _assert_refused(q, kv, (iptr.cpu(), slots), {"out": sentinel})
    _assert_refused(q, kv, (iptr, slots.cpu()), {"out": sentinel})
    _assert_refused(
        q, kv, kwargs={"indices": idx, "topk_length": iptr[:2].cpu(), "out": sentinel}
    )
    if torch.cuda.device_count() >= 2:
        other = torch.device("cuda", 1 if q.device.index == 0 else 0)
        _assert_refused(q, kv.to(other), (iptr, slots), {"out": sentinel})
        _assert_refused(q, kv, (iptr, slots.to(other)), {"out": sentinel})
        _assert_refused(q, kv, (iptr, slots), {"out": sentinel.to(other)})

    # Architecture and compiler-target compatibility checks (including warmup).
    for dev_arch, comp_target in (
        ("gfx950", "gfx950"),
        ("gfx1250", "gfx950"),
        ("gfx1250", "gfx1250-strict"),
        ("gfx1250-strict", "gfx1250"),
    ):
        with (
            patch.object(sparse_mla_decode, "_device_arch", return_value=dev_arch),
            patch.object(sparse_mla_decode, "get_rocm_arch", return_value=comp_target),
        ):
            _assert_refused(q, kv, kwargs={"indices": idx, "out": sentinel})
            with patch.object(sparse_mla_decode, "_run_compiled") as run:
                with pytest.raises(ValueError):
                    warmup(device=q.device, heads=(), return_lse=(False,))
                _require(run.call_count == 0, "refused warmup launched a kernel")
    with (
        patch.object(sparse_mla_decode, "_device_arch", return_value="gfx1250-strict"),
        patch.object(sparse_mla_decode, "_LAUNCHER_CACHE", {}),
        patch.object(sparse_mla_decode, "_REDUCE_CACHE", {}),
        patch.object(
            sparse_mla_decode,
            "get_rocm_arch",
            side_effect=(
                "gfx1250-strict",
                "gfx1250-strict",
                "gfx1250-strict:xnack-",
                "gfx1250-strict:xnack-",
                "gfx1250-strict",
                "gfx1250-strict",
            ),
        ),
        patch.object(sparse_mla_decode, "_run_compiled") as run,
    ):
        for _ in range(3):
            decode(q, kv, indices=idx, num_splits=2)
    launch, reduce, xnack_launch, xnack_reduce, launch_again, reduce_again = (
        call.args[0] for call in run.call_args_list
    )
    _require(
        launch is launch_again and launch is not xnack_launch,
        "producer cache must distinguish compiler target suffixes",
    )
    _require(
        reduce is reduce_again and reduce is not xnack_reduce,
        "reducer cache must distinguish compiler target suffixes",
    )

    # Confirm the next valid GPU call still produces the exact reference output.
    _check(
        decode(q, kv, indices=idx, num_splits=2, return_lse=True, out=sentinel),
        run_torch(q, kv, idx),
        "post-refusal recovery",
    )


def _cold_hbm_rounds(candidates, flush_buf):
    graphs = []
    for fn in candidates.values():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        graphs.append((graph, out))  # Keep captured outputs alive through replay.

    # Poison captured outputs before replay so post-timing checks prove replay wrote them.
    for _, (out_tensor, _) in graphs:
        out_tensor.fill_(float("nan"))

    round_medians = [[] for _ in graphs]
    for rnd in range(5):
        for timed, count in ((False, 5), (True, 30)):
            if timed:
                for _, (out_tensor, _) in graphs:
                    out_tensor.fill_(float("nan"))
            events = [[] for _ in graphs]
            for i, off in itertools.product(range(count), range(len(graphs))):
                j = (rnd + i + off) % len(graphs)
                flush_buf.fill_(1)
                if timed:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                graphs[j][0].replay()
                if timed:
                    end.record()
                    events[j].append((start, end))
            torch.cuda.synchronize()
        for samples, pairs in zip(round_medians, events):
            samples.append(
                median(start.elapsed_time(end) * 1000 for start, end in pairs)
            )
    return (
        dict(zip(candidates, round_medians)),
        dict(zip(candidates, (out for _, out in graphs))),
    )


def _cold_unique_pool_rows(max_draws):
    l2_bytes = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 0
    min_rows = max(
        1 << 20,
        16 * max_draws,
        math.ceil(4 * l2_bytes / _RECORD_BYTES) if l2_bytes else 0,
    )
    return 1 << (min_rows - 1).bit_length()


def _build_shared_cold_pool(max_draws):
    pool_rows = _cold_unique_pool_rows(max_draws)
    pool_bytes = pool_rows * _RECORD_BYTES
    # Conservative VRAM preflight: pool + 512 MiB flush + compact FP64 ref + graph workspaces.
    est_bytes = pool_bytes + 512 * 1024 * 1024 + max_draws * 16384 + 512 * 1024 * 1024
    free_bytes, _ = torch.cuda.mem_get_info()
    if est_bytes > int(free_bytes * 0.70) or (free_bytes - est_bytes) < (2 << 30):
        raise RuntimeError(
            f"Insufficient free VRAM ({free_bytes / (1 << 30):.2f} GiB) for "
            f"cold-unique pool ({pool_rows} rows, est {est_bytes / (1 << 30):.2f} GiB)"
        )
    gen = torch.Generator(device="cuda").manual_seed(42)
    return _cache(pool_rows, gen).unsqueeze(1)


@benchmark()
def bench_decode(
    tokens,
    heads,
    topk,
    triton_decode=None,
    *,
    flush_buf=None,
    shared_kv=None,
    unique_indices=False,
):
    gen = torch.Generator(device="cuda").manual_seed(42)
    q = _q(tokens, heads, gen)
    kv = (
        shared_kv
        if shared_kv is not None
        else _cache(max(2048, topk), gen).unsqueeze(1)
    )
    if unique_indices:
        draws = tokens * topk
        _require(draws <= kv.shape[0], f"draws {draws} > pool rows {kv.shape[0]}")
        idx = torch.randperm(
            kv.shape[0], dtype=torch.int32, device="cuda", generator=gen
        )[:draws].view(tokens, topk)
    else:
        idx = torch.randint(
            0,
            kv.shape[0],
            (tokens, topk),
            dtype=torch.int32,
            device="cuda",
            generator=gen,
        )
    out = torch.full((tokens, heads, 512), float("nan"), dtype=q.dtype, device=q.device)
    ref = run_torch(q, kv, idx)
    cold_hbm = flush_buf is not None
    candidates = {
        ("flydsl_dense" if cold_hbm else "flydsl"): lambda: decode(
            q, kv, indices=idx, has_invalid=False, out=out
        ),
    }
    if cold_hbm:
        kv_indptr = torch.arange(tokens + 1, dtype=idx.dtype, device=q.device) * topk
        kv_indices = idx.flatten().contiguous()
        csr_out = torch.full_like(out, float("nan"))
        candidates["flydsl_csr"] = lambda: decode(
            q, kv, kv_indptr, kv_indices, has_invalid=False, out=csr_out
        )
    if triton_decode is not None:
        # The gfx1250 Triton fused path miscomputes this short-topk shape at B >= 32.
        triton_splits = 2 if heads == 96 and topk == 256 and tokens >= 32 else None
        candidates["triton"] = lambda: (
            triton_decode(
                q[..., :512],
                q[..., 512:],
                kv,
                idx[:, None],
                _SCALE,
                kv_splits=triton_splits,
            ).squeeze(0),
            None,
        )
    ret = {"gfx": get_gfx_runtime(), "pool_rows": kv.shape[0]}
    flops = 2 * tokens * heads * topk * (576 + 512)
    nbytes = tokens * (heads * (576 + 512) * 2 + topk * (_RECORD_BYTES + 4))
    if cold_hbm:
        for name, fn in candidates.items():
            ret[f"{name} err"] = _check(fn(), ref, name, return_lse=False)
        _require(torch.equal(out, csr_out), (tokens, heads, topk))
        rounds, replayed = _cold_hbm_rounds(candidates, flush_buf)
        for name, got in replayed.items():
            ret[f"{name} err"] = _check(got, ref, f"{name} replay", return_lse=False)
        _require(
            torch.equal(replayed["flydsl_dense"][0], replayed["flydsl_csr"][0]),
            (tokens, heads, topk),
        )
    for name, fn in candidates.items():
        if cold_hbm:
            samples = rounds[name]
            us = median(samples)
            ret[f"{name} [min-max] us"] = f"[{min(samples):.3f}-{max(samples):.3f}]"
        else:
            got, us = run_perftest(fn, testGraph=True)
            ret[f"{name} err"] = _check(got, ref, name, return_lse=False)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    if cold_hbm and "triton" in candidates:
        ret["Dense vs Triton"] = ret["triton us"] / ret["flydsl_dense us"]
        ret["CSR vs Triton"] = ret["triton us"] / ret["flydsl_csr us"]
    return ret


def _require_gfx():
    if not torch.cuda.is_available():
        pytest.skip("Sparse MLA decode requires ROCm hardware")
    arch = get_gfx_runtime()
    if arch not in _ARCHS:
        pytest.skip(f"Sparse MLA decode unsupported on {arch}")


def _gen():
    return torch.Generator(device="cuda").manual_seed(42)


@pytest.mark.parametrize("heads", _HEADS)
def test_accuracy(heads):
    _require_gfx()
    _accuracy(heads, _gen())


@pytest.mark.parametrize("topk,expected", ((2048, 32), (256, 4)))
def test_head_groups_auto_num_splits(topk, expected):
    _require(
        sparse_mla_decode.auto_num_splits(1, topk, 192, waves_per_cta=4, ctas_per_cu=3)
        == expected,
        "unexpected grouped auto split count",
    )


def test_head_groups_dispatch():
    mla = sparse_mla_decode
    arch = "gfx1250"
    kv = torch.empty((1, _RECORD_BYTES), dtype=torch.uint8, device="cpu")
    cases = [
        (1, h, mode, None, 16, h // 16, "fast_small")
        for h, mode in itertools.product((64, 96, 128), ("csr", "dense", "dense_len"))
    ]
    cases += [
        (2, 128, "dense", None, 128, 1, "fast"),
        (1, 12, "dense", None, 12, 1, "fast_small"),
        (1, 128, "dense", 33, 16, 8, "general"),
    ]
    with (
        patch.object(
            torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
        ),
        patch.object(torch.cuda, "device") as select_device,
        patch.object(torch.cuda, "current_stream") as current_stream,
        patch.object(mla, "_LAUNCHER_CACHE", {}),
        patch.object(mla, "_REDUCE_CACHE", {}),
        patch.object(mla, "_is_capturing", return_value=False),
        patch.object(mla, "_device_arch", return_value=arch),
        patch.object(mla, "_device_cu_num", return_value=192),
        patch.object(mla, "get_rocm_arch", return_value=arch),
        patch.object(mla, "_workspace", return_value=(None, None)),
        patch.object(mla, "ptr_arg"),
        patch.object(mla, "_get_launcher") as launch,
        patch.object(mla, "_get_reduce") as reduce,
        patch.object(mla, "_run_compiled") as run,
    ):
        for b, h, mode, splits, kernel_heads, groups, variant in cases:
            q = torch.empty((b, h, 576), dtype=torch.bfloat16, device=kv.device)
            slots = torch.zeros((b, 2048), dtype=torch.int32, device=kv.device)
            if mode == "csr":
                indptr = slots.new_tensor((0, 2048))
                decode(q, kv, indptr, slots.flatten(), num_splits=splits)
            else:
                lengths = slots.new_full((b,), 2048) if mode == "dense_len" else None
                decode(q, kv, indices=slots, topk_length=lengths, num_splits=splits)
            launch.assert_called_with(
                arch,
                False,
                q.get_device(),
                kernel_heads,
                mode,
                True,
                True,
                False,
                (4, 4),
            )
            reduce.assert_called_with(arch, q.get_device(), False, variant)
            select_device.assert_called_with(q.device)
            current_stream.assert_called_with(q.device)
            producer, reducer = run.call_args_list
            _require(
                producer.args[0] is launch.return_value and producer.args[9] == groups,
                "incorrect producer or head-group count",
            )
            _require(reducer.args[0] is reduce.return_value, "incorrect reducer")
            run.reset_mock()
            mla._LAUNCHER_CACHE.clear()
            mla._REDUCE_CACHE.clear()

        # Short-K (<=256) B>1 head-group S=1 dispatch scales with CU count and respects overrides.
        short_cases = [
            (96, 32, 96, 256, "dense", None, 16, 6, False),
            (96, 32, 96, 256, "csr", None, 16, 6, False),
            (96, 32, 96, 256, "dense_len", None, 16, 6, False),
            (96, 64, 96, 256, "dense", None, 96, 1, False),
            (192, 64, 96, 256, "dense", None, 16, 6, False),
            (96, 32, 96, 256, "dense", 2, 96, 1, True),
            (96, 32, 96, 512, "dense", None, 96, 1, True),
        ]
        for (
            cu,
            b,
            h,
            k,
            mode,
            splits,
            kernel_heads,
            groups,
            expect_split,
        ) in short_cases:
            with patch.object(mla, "_device_cu_num", return_value=cu):
                q = torch.empty((b, h, 576), dtype=torch.bfloat16, device=kv.device)
                slots = torch.zeros((b, k), dtype=torch.int32, device=kv.device)
                if mode == "csr":
                    indptr = (
                        torch.arange(b + 1, dtype=torch.int32, device=kv.device) * k
                    )
                    decode(q, kv, indptr, slots.flatten(), num_splits=splits)
                else:
                    lengths = slots.new_full((b,), k) if mode == "dense_len" else None
                    decode(q, kv, indices=slots, topk_length=lengths, num_splits=splits)
                launch.assert_called_with(
                    arch,
                    False,
                    q.get_device(),
                    kernel_heads,
                    mode,
                    True,
                    expect_split,
                    False,
                    (4, 4),
                )
                _require(
                    len(run.call_args_list) == (2 if expect_split else 1),
                    "reducer launch does not match split-K selection",
                )
                producer = run.call_args_list[0]
                _require(
                    producer.args[0] is launch.return_value
                    and producer.args[9] == groups,
                    "incorrect producer or head-group count",
                )
                run.reset_mock()
                mla._LAUNCHER_CACHE.clear()

        q = torch.zeros((1, 12, 576), dtype=torch.bfloat16)
        slots = torch.zeros((1, 2048), dtype=torch.int32)
        for k, hint, expected in ((2048, 256, 4), (256, 2048, 4)):
            decode(q, kv, indices=slots[:, :k], expected_topk=hint)
            _require(
                run.call_args_list[0].args[8] == expected, "expected_topk split count"
            )
            run.reset_mock()


def test_refused_calls_cpu():
    mla = sparse_mla_decode
    q = torch.ones((2, 12, 576), dtype=torch.bfloat16)
    kv = torch.zeros((4, _RECORD_BYTES), dtype=torch.uint8)
    idx = torch.zeros((2, 8), dtype=torch.int32)
    sentinel = torch.full((2, 12, 512), 3.5, dtype=torch.bfloat16)
    iptr = torch.tensor([0, 8, 16], dtype=torch.int32)
    slots = idx.flatten()
    _assert_refused(
        q, kv, (iptr, slots), {"out": sentinel}, reason="q must be on a CUDA device"
    )
    fake_q = FakeTensorMode().from_tensor(q)
    with patch.object(mla, "_run_compiled") as run:
        _require(
            supported(fake_q, kv, indices=idx) is False, "FakeTensor was supported"
        )
        with pytest.raises(
            ValueError,
            match=r"q must be a real CUDA tensor \(FakeTensor is not supported\)",
        ):
            decode(fake_q, kv, indices=idx)
        run.assert_not_called()
    with pytest.raises(ValueError, match="unsupported sparse MLA decode device: cpu"):
        warmup(device="cpu")
    with (
        patch.object(torch.cuda, "current_device") as current_device,
        patch.object(mla, "_run_compiled") as run,
    ):
        for kwargs, reason in (
            ({"heads": (12, 13)}, "heads"),
            ({"num_splits": (1, True)}, "num_splits"),
            ({"num_splits": True}, "num_splits"),
            ({"num_splits": (1, 1.5)}, "num_splits"),
            (
                {"num_splits": (1, 1025)},
                r"num_splits entries must be integers in \[1, 1024\]",
            ),
            (
                {
                    "index_dtypes": (
                        (torch.int32, torch.int32),
                        (torch.int64, torch.float32),
                    )
                },
                "index_dtypes",
            ),
            ({"index_dtypes": ((torch.int32,),)}, "index_dtypes"),
            ({"index_modes": "csr"}, "index_modes"),
            ({"index_modes": iter(["dense"])}, "index_modes"),
            ({"has_invalid": True}, "has_invalid"),
            ({"return_lse": iter([True])}, "return_lse"),
        ):
            with pytest.raises(ValueError, match=rf"^warmup {reason}"):
                warmup(**kwargs)
        current_device.assert_not_called()
        run.assert_not_called()
    guard_overlap = torch.zeros(12 * 512 + 2, dtype=torch.bfloat16).as_strided(
        (1, 12, 514), (6144, 512, 1)
    )
    empty_kv = torch.empty((0, _RECORD_BYTES), dtype=torch.uint8)
    with (
        patch.object(
            torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
        ),
        patch.object(mla, "_device_arch", return_value="gfx1250"),
        patch.object(mla, "get_rocm_arch", return_value="gfx1250"),
    ):
        for args, kwargs in (
            ((), {"indices": torch._neg_view(idx + 1), "out": sentinel}),
            ((), {"indices": idx, "out": torch._neg_view(sentinel)}),
            ((torch._neg_view(iptr), slots), {"out": sentinel}),
            ((iptr, torch._neg_view(slots)), {"out": sentinel}),
            ((), {"indices": idx, "expected_topk": float("inf"), "out": sentinel}),
            ((), {"indices": idx, "expected_topk": 0, "out": sentinel}),
            ((), {"indices": idx, "expected_topk": torch.tensor([1]), "out": sentinel}),
            ((), {"indices": idx, "has_invalid": "False", "out": sentinel}),
            (
                (),
                {"indices": idx, "has_invalid": torch.tensor([0, 1]), "out": sentinel},
            ),
            ((), {"indices": idx, "return_lse": "False", "out": sentinel}),
            ((), {"indices": idx, "return_lse": torch.tensor([0, 1]), "out": sentinel}),
            ((), {"indices": idx, "softmax_scale": float("nan"), "out": sentinel}),
        ):
            _assert_refused(q, kv, args=args, kwargs=kwargs)
        _assert_refused(
            torch._neg_view(q), kv, kwargs={"indices": idx, "out": sentinel}
        )
        _assert_refused(q[:1], kv, kwargs={"indices": idx[:1], "out": guard_overlap})
        pool = torch.zeros((2, 12, 1088), dtype=torch.bfloat16)
        _assert_refused(
            pool[..., 512:], kv, kwargs={"indices": idx, "out": pool[..., :514]}
        )
        _assert_refused(
            q, empty_kv, kwargs={"indices": idx, "has_invalid": False, "out": sentinel}
        )
        _assert_refused(
            q,
            kv,
            kwargs={"indices": idx, "num_splits": 1025, "out": sentinel},
            reason=r"num_splits must be an integer in \[1, 1024\]",
        )
        wide = idx[:, :1].expand(-1, 65537)
        _require(
            supported(q, kv, indices=wide[:, :-1], num_splits=1024),
            "K=65536 and num_splits=1024 must be supported",
        )
        _assert_refused(
            q,
            kv,
            kwargs={"indices": wide, "out": sentinel},
            reason="indices K must be at most 65536",
        )
        expanded = torch.zeros(1, dtype=torch.int32).expand((1 << 63) - 1)
        _assert_refused(
            q,
            kv,
            (iptr, expanded),
            {"out": sentinel},
            reason="kv_indices must have at most",
        )
        _assert_refused(
            q[:1],
            kv,
            kwargs={"indices": expanded[None, :], "out": sentinel[:1]},
            reason="indices K must be at most 65536",
        )
        for bad_target in ("gfx950", "gfx1250-strict"):
            with patch.object(mla, "get_rocm_arch", return_value=bad_target):
                _assert_refused(q, kv, kwargs={"indices": idx, "out": sentinel})
                with patch.object(mla, "_run_compiled") as run:
                    with pytest.raises(ValueError):
                        warmup(device="cuda:0", heads=(), return_lse=(False,))
                    _require(run.call_count == 0, "refused warmup launched a kernel")
        local, remote = torch.device("cuda:0"), torch.device("cuda:1")
        for other, name in (
            (kv, "kv_buffer"),
            (iptr, "kv_indptr"),
            (slots, "kv_indices"),
            (sentinel, "out"),
        ):
            with patch.object(
                torch.Tensor,
                "device",
                property(lambda t, other=other: remote if t is other else local),
            ):
                _assert_refused(q, kv, (iptr, slots), {"out": sentinel}, reason=name)
        # Confirm a valid call still dispatches after all refused calls.
        _require(
            supported(q, kv, indices=idx, out=sentinel),
            "valid dense call with out was refused",
        )
        with (
            patch.object(torch.cuda, "device"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(mla, "_device_cu_num", return_value=192),
            patch.object(mla, "ptr_arg"),
            patch.object(mla, "_get_launcher") as launch,
            patch.object(mla, "_LAUNCHER_CACHE", {}),
            patch.object(mla, "_REDUCE_CACHE", {}),
            patch.object(mla, "_is_capturing", return_value=False) as capture,
            patch.dict(os.environ, {"COMPILE_ONLY": "0"}),
            patch.object(mla, "_run_compiled") as run,
        ):
            got_out, got_lse = decode(q, kv, indices=idx, num_splits=1, out=sentinel)
            _require(
                got_out is sentinel and got_lse is None,
                "no-LSE call must reuse out and return no LSE",
            )
            _require(
                run.call_count == 1 and run.call_args.args[0] is launch.return_value,
                "S=1 must launch only the producer",
            )

            capture.return_value = True
            run.reset_mock()
            widths = (4, 4)
            launcher_key = (
                "gfx1250",
                False,
                q.get_device(),
                12,
                "dense",
                True,
                True,
                False,
                widths,
            )
            producer = SimpleNamespace(_cf_by_specialization={widths: object()})
            reducer = SimpleNamespace(_cf=object())
            reduce_key = ("gfx1250", q.get_device(), False, "fast_small")
            for cache, key, exe in (
                (mla._REDUCE_CACHE, reduce_key, reducer),
                (mla._LAUNCHER_CACHE, launcher_key, producer),
            ):
                cache[key] = exe
                with pytest.raises(RuntimeError, match="not warmed"):
                    decode(q, kv, indices=idx, num_splits=2, out=sentinel)
                run.assert_not_called()
                del cache[key]

            mla._LAUNCHER_CACHE[launcher_key] = producer
            mla._REDUCE_CACHE[reduce_key] = reducer
            with patch.object(mla, "_COMPILE_LOCK") as lock:
                decode(q, kv, indices=idx, num_splits=2, out=sentinel)
                lock.__enter__.assert_not_called()
            producer_call, reducer_call = run.call_args_list
            _require(
                producer_call.args[0] is producer,
                "capture did not reuse the warmed producer",
            )
            _require(
                reducer_call.args[0] is reducer,
                "capture did not reuse the warmed reducer",
            )


def test_concurrent_cold_compile_cpu():
    mla = sparse_mla_decode
    kv = torch.zeros((1, _RECORD_BYTES), dtype=torch.uint8)
    slots = torch.zeros((2, 1), dtype=torch.int32)
    queries = [torch.zeros((2, h, 576), dtype=torch.bfloat16) for h in (12, 16)]
    run_compiled = mla._run_compiled
    active = threading.Lock()

    def compile_locked(exe, *args, **kwargs):
        _require(
            mla._COMPILE_LOCK.locked(),
            "cold materialization ran without the compile lock",
        )
        _require(active.acquire(blocking=False), "cold compilations overlapped")
        try:
            run_compiled(exe, *args, **kwargs)
            _require(
                exe._last_compiled is not None, "FlyDSL did not compile the producer"
            )
        finally:
            active.release()

    def launch(q, start):
        start.wait(timeout=30)
        decode(q, kv, indices=slots, num_splits=1)

    with (
        patch.dict(
            os.environ,
            {
                "COMPILE_ONLY": "1",
                "FLYDSL_RUNTIME_ENABLE_CACHE": "0",
                "FLYDSL_GPU_ARCH": "gfx1250",
            },
        ),
        patch.object(
            torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
        ),
        patch.object(torch.cuda, "device"),
        patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0)
        ),
        patch.object(mla, "_device_arch", return_value="gfx1250"),
        patch.object(mla, "_device_cu_num", return_value=192),
        patch.object(mla, "_is_capturing", return_value=False),
        patch.object(mla, "_run_compiled", side_effect=compile_locked) as run,
        ThreadPoolExecutor(2) as pool,
    ):
        _require(env.compile.compile_only, "compile-only must prohibit GPU launches")
        for pair in range(4):
            start = threading.Barrier(2)
            with patch.object(mla, "_LAUNCHER_CACHE", {}):
                futures = [pool.submit(launch, q, start) for q in queries]
                for future in futures:
                    future.result()
            _require(
                run.call_count == 2,
                f"cold compile pair {pair + 1} must materialize both producers",
            )
            run.reset_mock()


def test_cold_graph_capture():
    _require_gfx()
    mla = sparse_mla_decode
    gen = _gen()
    q, kv = _q(2, 12, gen), _cache(4, gen)
    indptr = torch.tensor([0, 2, 4], device=q.device, dtype=torch.int64)
    slots = torch.arange(4, device=q.device, dtype=torch.int64)
    out = torch.full((2, 12, 512), float("nan"), device=q.device, dtype=q.dtype)
    opts = {
        "heads": (12,),
        "index_modes": ("csr",),
        "has_invalid": (False,),
        "num_splits": (2,),
        "return_lse": (True,),
    }

    def call():
        return decode(
            q,
            kv,
            indptr,
            slots,
            num_splits=2,
            has_invalid=False,
            return_lse=True,
            out=out,
        )

    with (
        patch.object(mla, "_LAUNCHER_CACHE", {}),
        patch.object(mla, "_REDUCE_CACHE", {}),
    ):
        warmup(device=q.device, **opts)
        graph = torch.cuda.CUDAGraph()
        with patch.object(mla, "_run_compiled") as run:
            with (
                torch.cuda.graph(graph),
                pytest.raises(RuntimeError, match="not warmed"),
            ):
                call()
            run.assert_not_called()
        _require(out.isnan().all(), "cold capture modified the output")

        warmup(device=q.device, index_dtypes=((torch.int64, torch.int64),), **opts)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = call()
        graph.replay()
        _check(got, run_torch(q, kv, slots.view(2, 2)), "int64 CSR graph after warmup")


def test_multi_stream_concurrency():
    _require_gfx()
    gen = _gen()
    kv = _cache(193, gen)
    warmup(
        device=kv.device,
        heads=(12,),
        index_modes=("dense",),
        has_invalid=(True,),
        num_splits=(2, 3),
        return_lse=(True,),
    )
    streams = [torch.cuda.Stream(device=kv.device) for _ in range(4)]
    cases = []
    for stream, splits in itertools.product(streams, (2, 3)):
        q = _q(2, 12, gen)
        indices = torch.randint(
            -1, len(kv), (2, 193), generator=gen, device=q.device, dtype=torch.int32
        )
        cases.append((stream, splits, q, indices, run_torch(q, kv, indices)))
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(kv.device))

    results = []
    for round_idx in range(3):
        for i, (stream, splits, q, indices, ref) in enumerate(cases):
            with torch.cuda.stream(stream):
                out = torch.full(
                    (2, 12, 512), float("nan"), device=q.device, dtype=q.dtype
                )
                got = decode(
                    q, kv, indices=indices, num_splits=splits, return_lse=True, out=out
                )
            results.append(
                (got, ref, f"round {round_idx}, stream {i // 2}, S={splits}")
            )
    for stream in streams:
        stream.synchronize()
    for got, ref, label in results:
        _check(got, ref, label)


def test_e4m3_256byte_and_strict_parity():
    _require_gfx()
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("Native block-eight E4M3 conversion requires gfx1250 B0")
    _e4m3_256byte_and_strict_parity()


def _e4m3_256byte_and_strict_parity():
    mla = sparse_mla_decode
    encodings = torch.arange(256, device="cuda", dtype=torch.int32)
    kv = torch.zeros((256, _RECORD_BYTES), device=encodings.device, dtype=torch.uint8)
    kv[encodings.long(), encodings.long()] = encodings.to(torch.uint8)
    kv[:, 512:528].view(torch.float32).fill_(256.0)
    finite = (encodings & 0x7F) != 0x7F
    slots = torch.where(finite, encodings, -1).view(1, -1)

    def launch(exe, q, indices):
        heads = q.shape[1]
        out = torch.zeros((1, heads, 512), device=q.device, dtype=q.dtype)
        lse = torch.full((1, heads), float("nan"), device=q.device, dtype=torch.float32)
        ptrs = map(mla.ptr_arg, (q, kv, indices, indices, out, lse))
        mla._run_compiled(
            exe,
            *ptrs,
            1,
            1,
            1,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            indices.stride(0),
            indices.stride(1),
            indices.stride(0),
            indices.shape[1],
            _SCALE * mla.LOG2E,
            torch.cuda.current_stream(q.device),
        )
        return out, lse

    for heads in (12, 96):
        q = torch.zeros((1, heads, 576), device=kv.device, dtype=torch.bfloat16)
        # Launch H=96 directly: single-token public dispatch groups it into H=16.
        launchers = [
            mla.build_sparse_mla_decode_fp8ds_module(
                heads, "dense", True, False, True, strict=strict
            )
            for strict in (False, True)
        ]

        native, strict = (launch(exe, q, slots) for exe in launchers)
        _require(
            torch.equal(native[0].view(torch.int16), strict[0].view(torch.int16)),
            f"H={heads}: native/strict bitwise output parity",
        )
        _require(
            torch.equal(native[1].view(torch.int32), strict[1].view(torch.int32)),
            f"H={heads}: native/strict bitwise LSE parity",
        )
        _check(native, run_torch(q, kv, slots), f"H={heads}: finite E4M3 encodings")
        for byte in (0x7F, 0xFF):
            poisoned = torch.where(encodings == byte, encodings, -1).view(1, -1)
            native, strict = (launch(exe, q, poisoned)[0] for exe in launchers)
            nan_mask = native.isnan()
            _require(
                nan_mask[..., byte].all(), (heads, byte, "E4M3 NaN must propagate")
            )
            _require(
                torch.equal(nan_mask, strict.isnan()),
                (heads, byte, "native/strict NaN mask"),
            )
            _require(
                torch.equal(
                    native[~nan_mask].view(torch.int16),
                    strict[~nan_mask].view(torch.int16),
                ),
                (heads, byte, "native/strict non-NaN output parity"),
            )


@pytest.mark.parametrize("heads", (64, 96, 128))
def test_head_groups_accuracy(heads):
    _require_gfx()
    _head_groups_accuracy(heads, _gen())


def test_head_groups_empty():
    _require_gfx()
    _head_groups_empty(_gen())


def test_head_groups_strided_graph():
    _require_gfx()
    _head_groups_strided_graph(_gen())


def test_high_scale_splitk():
    _require_gfx()
    _high_scale_splitk()


def test_long_row_fp32_envelope():
    _require_gfx()
    width = 65536
    # A full tile anchors the max at 0; RoPE encodes the base-2 tail logits
    # independently of V. Reuse records rather than materializing the full KV row.
    cases = (
        ("A+A+B", (-22.5, -22.5, -20.625), 0, 1),
        ("uniform", (-24.25,), 0, 1),
        ("constant V", (-24.0,), 1, 1),
        ("general reducer", (-24.25,), 0, 1024),
    )
    for name, tail, tail_v, splits in cases:
        repeats = (width - 64) // len(tail)
        kv = torch.zeros(
            (1 + len(tail), _RECORD_BYTES), dtype=torch.uint8, device="cuda"
        )
        kv[:, 512:528].view(torch.float32).fill_(1.0)
        kv[: 1 + tail_v * len(tail), :512] = 0x38  # OCP E4M3 1.0.
        kv[1:, 528:].view(torch.bfloat16)[:, 0] = torch.tensor(
            tail, dtype=torch.bfloat16, device=kv.device
        )
        indices = torch.zeros((1, width), dtype=torch.int32, device=kv.device)
        indices[0, 64:] = torch.arange(
            1, len(tail) + 1, dtype=torch.int32, device=kv.device
        ).repeat(repeats)
        tail_weight = repeats * math.fsum(2.0**x for x in tail)
        den = 64 + tail_weight
        for heads in (12, 16):
            q = torch.zeros((1, heads, 576), dtype=torch.bfloat16, device=kv.device)
            q[..., 512] = 1
            got = decode(
                q,
                kv,
                indices=indices,
                num_splits=splits,
                return_lse=True,
                softmax_scale=math.log(2),
            )
            ref = (
                torch.full_like(
                    got[0], (64 + tail_v * tail_weight) / den, dtype=torch.float64
                ),
                torch.full_like(got[1], math.log(den), dtype=torch.float64),
            )
            label = f"{name}, H={heads}, K={width}, S={splits}"
            _check(got, ref, label)
            if tail_v:
                _require(torch.equal(got[0], torch.ones_like(got[0])), label)


def test_reducer_splits_and_holes():
    _require_gfx()
    _reducer_splits_and_holes(_gen())


def test_empty():
    _require_gfx()
    _empty(_gen())


def test_strided_and_graph():
    _require_gfx()
    _strided_and_graph(_gen())


def test_past_4gib():
    _require_gfx()
    _past_4gib(_gen())


def test_negative_predicate():
    _require_gfx()
    _negative_predicate(_gen())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-b", "--batch", type=int, nargs="+")
    parser.add_argument("--heads", type=int, nargs="+", choices=_HEADS, default=_HEADS)
    parser.add_argument(
        "--cold-hbm", action="store_true", help="Flush 512 MiB before each graph replay"
    )
    parser.add_argument(
        "--pool-mode",
        choices=("cold-unique", "small-flushed"),
        default="cold-unique",
        help="KV pool regime for --cold-hbm (default: large unique-gather pool)",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Run only the benchmark and its checks",
    )
    parser.add_argument("--skip-bench", action="store_true", help="Run only the tests")
    args = parser.parse_args()
    if args.skip_tests and args.skip_bench:
        parser.error("--skip-tests and --skip-bench are mutually exclusive")
    shapes = [(h, k) for h, k in _STAGE0 if h in args.heads]
    if args.skip_tests and not shapes:
        parser.error(
            f"no benchmark shapes for --heads {args.heads}; "
            f"benchmarked heads are {tuple(h for h, _ in _STAGE0)}"
        )
    if not args.skip_tests:
        test_head_groups_auto_num_splits(2048, 32)
        test_head_groups_auto_num_splits(256, 4)
        test_head_groups_dispatch()
        test_refused_calls_cpu()
        test_concurrent_cold_compile_cpu()
    if not torch.cuda.is_available():
        if args.skip_tests:
            parser.error("--skip-tests requires a ROCm device for benchmarking")
        aiter.logger.warning("No ROCm device; only CPU tests were run")
        return
    if get_gfx_runtime() not in _ARCHS:
        aiter.logger.warning(
            "Sparse MLA decode unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    if not args.skip_tests:
        gen = _gen()
        for heads in args.heads:
            _accuracy(heads, gen)
            if heads in (64, 96, 128):
                _head_groups_accuracy(heads, gen)
        if 128 in args.heads:
            _head_groups_empty(gen)
            _head_groups_strided_graph(gen)
        _high_scale_splitk()
        test_long_row_fp32_envelope()
        _reducer_splits_and_holes(gen)
        _empty(gen)
        _strided_and_graph(gen)
        _past_4gib(gen)
        _negative_predicate(gen)
        test_cold_graph_capture()
        test_multi_stream_concurrency()
        if get_gfx_runtime() == "gfx1250":
            _e4m3_256byte_and_strict_parity()
    if args.skip_bench:
        return
    try:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "sglang" and not (exc.name or "").startswith("sglang."):
            raise
        aiter.logger.warning("SGLang not installed; no head-to-head Triton results")
        triton_sparse_mla_decode_splitk = None
    bench_heads = {h for h, _ in _STAGE0}
    unbenchmarked = [h for h in args.heads if h not in bench_heads]
    if not shapes:
        aiter.logger.warning("Skipping benchmark: no shapes for --heads %s", args.heads)
        return
    if unbenchmarked and tuple(args.heads) != _HEADS:
        aiter.logger.warning(
            "No benchmark shapes for --heads %s; benchmarking %s only",
            unbenchmarked,
            [h for h, _ in shapes],
        )
    flush_buf = (
        torch.empty(128 * 1024 * 1024, dtype=torch.int32, device="cuda")
        if args.cold_hbm
        else None
    )
    batches = args.batch or (1, 8, 32, 64)
    if args.cold_hbm:
        cases = [
            (t, h, k)
            for h, k in shapes
            for t in batches
            if args.batch is not None or t != 8 or h in (12, 128)
        ]
    else:
        cases = [(t, h, k) for t, (h, k) in itertools.product(batches, shapes)]
    use_unique = args.cold_hbm and args.pool_mode == "cold-unique"
    shared_kv = (
        _build_shared_cold_pool(max((t * k for t, _, k in cases), default=2048))
        if use_unique
        else None
    )
    rows = [
        bench_decode(
            t,
            h,
            k,
            triton_sparse_mla_decode_splitk,
            flush_buf=flush_buf,
            shared_kv=shared_kv,
            unique_indices=use_unique,
        )
        for t, h, k in cases
    ]
    table = pd.DataFrame(rows).drop(
        columns=["flush_buf", "shared_kv", "unique_indices"], errors="ignore"
    )
    title = "Sparse MLA decode"
    if args.cold_hbm:
        table = table.drop(columns="triton_decode", errors="ignore")
        if use_unique:
            title += (
                " (large-pool unique-gather HIPGraph with 512 MiB pre-replay flush; "
                "median and range of five round medians)"
            )
        else:
            title += (
                " (flushed 2048-row small-pool HIPGraph; "
                "median and range of five round medians)"
            )
    aiter.logger.info("%s:\n%s", title, table.to_markdown(index=False))


if __name__ == "__main__":
    main()
