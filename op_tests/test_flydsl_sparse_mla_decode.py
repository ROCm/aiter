# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 fp8_ds_mla Split-K decode against an independent FP64 reference."""

import argparse
import itertools
import math
from statistics import median
from unittest.mock import PropertyMock, patch

import pandas as pd
import pytest
import torch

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


def _q(tokens, heads, gen, gain=1.0):
    return (
        torch.randn(tokens, heads, 576, device="cuda", generator=gen) * gain
    ).bfloat16()


def run_torch(q, kv, indices, lengths=None, softmax_scale=_SCALE):
    raw = kv.reshape(-1, _RECORD_BYTES)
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
    valid = indices >= 0
    if lengths is not None:
        valid &= torch.arange(indices.shape[1], device=q.device) < lengths[:, None]
    ids = torch.where(valid, indices.long(), 0)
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
    assert err == 0, (name, err)
    live = torch.isfinite(ref_lse)
    assert torch.equal(out[~live], torch.zeros_like(out[~live])), name
    if live.any():
        # A mean over the batch can hide one wrong head or query row.
        delta = (out.double() - ref_out)[live].norm(dim=-1)
        rel = delta / ref_out[live].norm(dim=-1)
        assert rel.max() < 1e-2, (name, rel.max().item())
    if return_lse:
        assert torch.isneginf(lse[~live]).all(), name
        err_lse = checkAllclose(
            ref_lse.float(), lse, rtol=1e-4, atol=1e-3, msg=f"{name} LSE"
        )
        assert err_lse == 0, (name, err_lse)
    else:
        assert lse is None, name
    return err


def _equal(a, b):
    assert torch.equal(a[0], b[0])
    assert (a[1] is None and b[1] is None) or torch.equal(a[1], b[1])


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
        assert torch.equal(out, torch.zeros_like(out))
        assert torch.isneginf(lse).all()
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
    assert storage[..., :2].isnan().all() and storage[..., 514:].isnan().all()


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
    assert torch.equal(got[0], torch.full_like(got[0], 2.0**121))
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
        assert torch.equal(got[0], torch.ones_like(got[0])), (a, b)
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
    assert torch.equal(got[0], torch.ones_like(got[0]))
    _check(got, run_torch(q, kv, idx), "split-K signed 3-split cancellation")


def _reducer_splits_and_holes(gen):
    kv = _cache(257, gen)
    split_counts = (2, 3, 5, 7, 8, 11, 16, 17, 31, 32, 33, 64)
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
            assert got[0] is out
            _check(got, run_torch(q, kv, slots), f"B={tokens}, H={heads}, {name}")
        assert storage[..., :2].isnan().all() and storage[..., 514:].isnan().all()

    po = torch.full((1, 32, 1, 512), float("nan"), device="cuda", dtype=torch.float32)
    pl = torch.zeros((1, 32, 1, 2), device=po.device, dtype=torch.float32)
    # Slot 0 has ds == 0; slot 1 has ds > 0 but exp2(-1024) underflows.
    pl[:, (1, 31), :, 1] = 1
    po[:, 31] = 3
    out = torch.empty((1, 1, 512), device=po.device, dtype=torch.bfloat16)
    lse_out = torch.empty((1, 1), device=po.device, dtype=torch.float32)
    target = sparse_mla_decode.get_rocm_arch()
    args = tuple(map(sparse_mla_decode.ptr_arg, (po, pl, out, lse_out)))
    stream = torch.cuda.current_stream()
    for variant in ("fast", "fast_small"):
        reduce = sparse_mla_decode._get_reduce(target, po.get_device(), True, variant)
        pl[:, 1, :, 0] = -1024
        sparse_mla_decode._run_compiled(reduce, *args, 1, 1, 32, 512, 512, stream)
        assert torch.equal(out, torch.full_like(out, 3)), variant
        assert torch.equal(lse_out, torch.zeros_like(lse_out)), variant
        # Give the poisoned slot positive weight to prove NaNs are observable.
        pl[:, 1, :, 0] = 0
        sparse_mla_decode._run_compiled(reduce, *args, 1, 1, 32, 512, 512, stream)
        assert out.isnan().all(), variant


def _empty(gen):
    q = _q(2, 12, gen)
    kv = torch.empty((0, _RECORD_BYTES), dtype=torch.uint8, device="cuda")
    ids = torch.empty(0, dtype=torch.int32, device="cuda")
    iptr = torch.zeros(3, dtype=torch.int32, device="cuda")
    for splits in (1, 4):
        out, lse = decode(q, kv, iptr, ids, num_splits=splits, return_lse=True)
        assert torch.equal(out, torch.zeros_like(out))
        assert torch.isneginf(lse).all()
        _equal(
            (out, lse),
            decode(
                q, kv, indices=ids.reshape(2, 0), num_splits=splits, return_lse=True
            ),
        )
    out, lse = decode(q[:0], kv, iptr[:1], ids, num_splits=16, return_lse=True)
    assert out.shape == (0, 12, 512) and lse.shape == (0, 12)
    dense = torch.full((2, 129), -1, dtype=torch.int32, device="cuda")
    out, lse = decode(q, kv, indices=dense, num_splits=1, return_lse=True)
    assert torch.equal(out, torch.zeros_like(out)) and torch.isneginf(lse).all()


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
    assert eager[0] is out
    _check((out[..., :512], eager[1]), run_torch(q, kv, slots), "strided CSR")
    assert storage[..., :2].isnan().all() and storage[..., 514:].isnan().all()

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
    idx = torch.arange(n, dtype=torch.int32, device="cuda").view(1, n)
    for heads, splits in itertools.product((12, 128), (1, 4)):
        q = _q(1, heads, gen)
        opts = {"has_invalid": False, "num_splits": splits, "return_lse": True}
        small = decode(q, kv, indices=idx, **opts)
        _equal(small, decode(q, pool, indices=idx + first, **opts))
        _check(small, run_torch(q, kv, idx), f"past 4 GiB: H={heads}, splits={splits}")


def _negative_predicate(gen):
    q, kv = _q(2, 12, gen), _cache(16, gen)
    idx = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    assert supported(q, kv, indices=idx)
    out = torch.empty((32, 3, 518), dtype=q.dtype, device=q.device).transpose(0, 1)[
        ..., 2:516
    ]
    assert out.shape == (3, 32, 514) and out.stride() == (518, 1554, 1)
    assert supported(_q(3, 32, gen), kv, indices=idx[:1].expand(3, -1), out=out)

    buf = torch.empty((4, 12, 576), dtype=q.dtype, device=q.device)
    assert supported(buf[::2], kv, indices=idx, out=buf[1::2, :, :512])
    buf = torch.empty((2, 12, 1088), dtype=q.dtype, device=q.device)
    assert supported(buf[:, :, :576], kv, indices=idx, out=buf[:, :, 576:])
    buf = torch.empty((3, 12, 576), dtype=q.dtype, device=q.device)
    assert not supported(buf[:-1], kv, indices=idx, out=buf[1:, :, :512])
    out = torch.empty((2, 12, 512), dtype=q.dtype, device=q.device)
    kv_alias = (
        out.view(torch.uint8).flatten()[: 16 * _RECORD_BYTES].view(16, _RECORD_BYTES)
    )
    assert not supported(q, kv_alias, indices=idx, out=out)

    iptr = torch.arange(3, dtype=torch.int64, device=q.device) * idx.shape[1]
    slots = idx.flatten().long()
    assert supported(q, kv, iptr, slots)
    assert not supported(q, kv, iptr, slots.to_sparse())
    # A dtype view requires an aligned storage offset; slice the storage instead.
    byte_buf = torch.empty(slots.numel() * 8 + 1, dtype=torch.uint8, device=q.device)
    misaligned = torch.empty(0, dtype=torch.int64, device=q.device).set_(
        byte_buf.untyped_storage()[1:], 0, slots.shape
    )
    assert misaligned.data_ptr() % 8 != 0
    assert not supported(q, kv, iptr, misaligned)

    for bad_q, bad_kv in (
        (q.cpu(), kv),
        (q.float(), kv),
        (q[:, :11], kv),
        (q[..., :-1], kv),
        (q[..., ::2], kv),
        (q, kv[:, :655]),
        (q, torch.empty((16, 657), dtype=torch.uint8, device="cuda")[:, 1:]),
    ):
        assert not supported(bad_q, bad_kv, indices=idx)
    out_overlap = torch.empty((1, 12, 512), dtype=q.dtype, device=q.device).as_strided(
        (2, 12, 512), (0, 512, 1)
    )
    for kwargs in (
        {"indices": idx.float()},
        {"indices": idx.flatten()},
        {"indices": idx[:1]},
        {"indices": idx.cpu()},
        {"indices": idx, "topk_length": idx.flatten().float()},
        {"indices": idx, "topk_length": idx[0, :1]},
        {"indices": idx, "num_splits": 0},
        {"indices": idx, "out": q[..., :510]},
        {"indices": idx, "out": q.float()},
        {"indices": idx, "out": out_overlap},
        {"indices": idx, "softmax_scale": 1e38},
        {"indices": idx, "softmax_scale": True},
        {"indices": idx, "kv_indptr": idx.flatten(), "kv_indices": idx.flatten()},
        {"kv_indptr": idx[0], "kv_indices": idx.flatten()},
        {},
    ):
        assert not supported(q, kv, **kwargs)
    with patch.object(sparse_mla_decode, "_device_arch", return_value="gfx950"):
        assert not supported(q, kv, indices=idx)
    with (
        patch.object(sparse_mla_decode, "_device_arch", return_value="gfx1250-strict"),
        patch.object(
            sparse_mla_decode,
            "get_rocm_arch",
            side_effect=("gfx1250", "gfx1250-strict", "gfx1250"),
        ),
        patch.object(sparse_mla_decode, "_run_compiled") as run,
    ):
        for _ in range(3):
            decode(q, kv, indices=idx, num_splits=2)
    assert sparse_mla_decode._is_strict_target("gfx1250", "gfx1250-strict:xnack-")
    assert sparse_mla_decode._is_strict_target("gfx1250-strict", "gfx1250")
    assert not sparse_mla_decode._is_strict_target("gfx1250", "gfx1250")
    launch, reduce, strict_launch, strict_reduce, launch_again, reduce_again = (
        call.args[0] for call in run.call_args_list
    )
    assert launch is launch_again and launch is not strict_launch
    assert reduce is reduce_again and reduce is not strict_reduce


def _cold_hbm_rounds(candidates, flush_buf):
    graphs = []
    for fn in candidates.values():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        graphs.append((graph, out))  # Keep captured outputs alive through replay.

    round_medians = [[] for _ in graphs]
    for rnd in range(5):
        for timed, count in ((False, 5), (True, 30)):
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
    return dict(zip(candidates, round_medians))


@benchmark()
def bench_decode(tokens, heads, topk, triton_decode=None, *, flush_buf=None):
    gen = torch.Generator(device="cuda").manual_seed(42)
    q = _q(tokens, heads, gen)
    kv = _cache(max(2048, topk), gen).unsqueeze(1)
    idx = torch.randint(
        0, kv.shape[0], (tokens, topk), dtype=torch.int32, device="cuda", generator=gen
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
        # The gfx1250 Triton fused path miscomputes this short-topk shape.
        triton_splits = (
            2 if heads == 96 and topk == 256 and (cold_hbm or tokens >= 32) else None
        )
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
    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * tokens * heads * topk * (576 + 512)
    nbytes = tokens * (heads * (576 + 512) * 2 + topk * (_RECORD_BYTES + 4))
    if cold_hbm:
        for name, fn in candidates.items():
            ret[f"{name} err"] = _check(fn(), ref, name, return_lse=False)
        assert torch.equal(out, csr_out), (tokens, heads, topk)
        rounds = _cold_hbm_rounds(candidates, flush_buf)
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
    assert (
        sparse_mla_decode.auto_num_splits(1, topk, 192, waves_per_cta=4, ctas_per_cu=3)
        == expected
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
        patch.object(torch.cuda, "device"),
        patch.object(torch.cuda, "current_stream"),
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
                arch, False, q.get_device(), kernel_heads, mode, True, True, False
            )
            reduce.assert_called_with(arch, q.get_device(), False, variant)
            producer, reducer = run.call_args_list
            assert (
                producer.args[0] is launch.return_value and producer.args[9] == groups
            )
            assert reducer.args[0] is reduce.return_value
            run.reset_mock()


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
        "--skip-tests",
        action="store_true",
        help="Run only the benchmark and its checks",
    )
    args = parser.parse_args()
    if not args.skip_tests:
        test_head_groups_auto_num_splits(2048, 32)
        test_head_groups_auto_num_splits(256, 4)
        test_head_groups_dispatch()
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
        _reducer_splits_and_holes(gen)
        _empty(gen)
        _strided_and_graph(gen)
        _past_4gib(gen)
        _negative_predicate(gen)
    try:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "sglang":
            raise
        aiter.logger.warning("SGLang not installed; no head-to-head Triton results")
        triton_sparse_mla_decode_splitk = None
    flush_buf = (
        torch.empty(128 * 1024 * 1024, dtype=torch.int32, device="cuda")
        if args.cold_hbm
        else None
    )
    shapes = ((h, k) for h, k in _STAGE0 if h in args.heads)
    batches = args.batch or (1, 8, 32, 64)
    if args.cold_hbm:
        # The PR's 14-shape table omits B=8 for H=16 and H=96.
        cases = (
            (t, h, k)
            for h, k in shapes
            for t in batches
            if args.batch is not None or t != 8 or h in (12, 128)
        )
    else:
        cases = ((t, h, k) for t, (h, k) in itertools.product(batches, shapes))
    rows = [
        bench_decode(t, h, k, triton_sparse_mla_decode_splitk, flush_buf=flush_buf)
        for t, h, k in cases
    ]
    table = pd.DataFrame(rows).drop(columns="flush_buf", errors="ignore")
    title = "Sparse MLA decode"
    if args.cold_hbm:
        table = table.drop(columns="triton_decode", errors="ignore")
        title += " (cold-HBM HIPGraph; median and range of five round medians)"
    aiter.logger.info("%s:\n%s", title, table.to_markdown(index=False))


if __name__ == "__main__":
    main()
