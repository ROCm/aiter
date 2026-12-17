# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test the gfx950 assembly path through the public sparse MLA wrapper."""

from itertools import accumulate

import pytest
import torch

from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

FP8 = torch.float8_e4m3fn
SCALE = 512**-0.5
BATCH = 512


@pytest.fixture
def gfx950():
    if not torch.cuda.is_available():
        pytest.skip("gfx950 GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not getattr(props, "gcnArchName", "").startswith("gfx950"):
        pytest.skip("gfx950 GPU required")


@pytest.fixture
def pp(gfx950, monkeypatch):
    from aiter.ops.asm import mla_pp

    calls = []
    launch = mla_pp._launch_op

    def checked_launch(*args):
        calls.append(True)
        launch(*args)

    monkeypatch.setenv("AITER_SPARSE_MLA_PP", "1")
    monkeypatch.setattr(mla_pp, "_launch_op", checked_launch)

    def checked_run(*args, **kwargs):
        calls.clear()
        result = run(*args, **kwargs)
        assert calls, "sparse_mla_fwd did not select PP"
        return result

    return checked_run


def random_fp8(shape, gen):
    return (
        0.6 * torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)
    ).to(FP8)


def csr(rows, batch):
    offsets = list(accumulate((row.numel() for row in rows), initial=0))
    offsets.extend([offsets[-1]] * (batch - len(rows)))
    return (
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        torch.cat(rows),
    )


def scales(q=1.0, kv=1.0):
    return tuple(torch.tensor([s], device="cuda", dtype=torch.float32) for s in (q, kv))


def run(
    q,
    kv,
    ptr,
    idx,
    qs,
    ks,
    *,
    out=None,
    return_lse=True,
    has_invalid=True,
    kv_splits=None,
):
    return sparse_mla_fwd(
        q,
        kv,
        ptr,
        idx,
        SCALE,
        kv_scale=ks,
        q_scale=qs,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        dot_precision="fp8",
        has_invalid=has_invalid,
        kv_splits=kv_splits,
        out=out,
        return_lse=return_lse,
    )


def assert_reference(q, kv, rows, qs, ks, out, lse, sample=None):
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    for i in range(len(rows)) if sample is None else sample:
        ids = rows[i]
        ids = ids[(ids >= 0) & (ids < len(kv))].long()
        if not ids.numel():
            assert torch.count_nonzero(out[i]) == 0
            assert torch.isneginf(lse[i]).all()
            continue
        values = kv.view(torch.uint8).index_select(0, ids).view(FP8).float() * ks
        logits = ((q[i].float() * qs) @ values.T) * SCALE
        ref = logits.softmax(-1) @ values
        error = ((out[i].float() - ref).norm() / ref.norm().clamp_min(1e-8)).item()
        assert error < 0.04, f"query {i}: relative L2 {error:.5f}"
        torch.testing.assert_close(lse[i], logits.logsumexp(-1), rtol=0, atol=0.04)


def test_pp_ragged_refills(pp):
    gen = torch.Generator(device="cuda").manual_seed(1967)
    counts = [0, 1, 63, 64, 65, 127, 128, 129, 193, 257, 512, 2051, 2176, 2304]
    q = random_fp8((BATCH, 32, 512), gen)
    kv = random_fp8((4096, 528), gen)[:, :512]
    rows = []
    for n in counts:
        ids = torch.randint(
            len(kv), (n,), device="cuda", dtype=torch.int32, generator=gen
        )
        ids[1::7] = -1
        ids[2::19] = len(kv)
        if n in (129, 193):
            ids.fill_(-1)
            ids[-1] = 0  # Slot zero is valid.
        if n == 512:
            ids.fill_(-2147483648)
        if n == 2176:
            ids[-128:] = -1
        rows.append(ids)
    ptr, idx = csr(rows, BATCH)
    qs, ks = scales(0.75, 1.25)
    out = torch.full_like(q, float("nan"), dtype=torch.bfloat16)
    actual, lse = pp(q, kv, ptr, idx, qs, ks, out=out)
    assert actual is out
    assert_reference(q, kv, rows, qs, ks, out, lse)
    assert torch.count_nonzero(out[len(rows) :]) == 0
    assert torch.isneginf(lse[len(rows) :]).all()
    again, again_lse = pp(q, kv, ptr.long(), idx.long(), qs, ks)
    assert torch.equal(out, again)
    assert torch.equal(lse, again_lse)


def test_pp_handoff_duplicate_head_fragments(pp):
    # Both 16-head QK fragments have identical inputs. A premature VALU
    # read of one score bank can pass a sampled relative-error check.
    n, keys = 1024, 2048
    gen = torch.Generator(device="cuda").manual_seed(4701)
    half = random_fp8((n, 16, 512), gen)
    q = torch.cat((half, half), dim=1)
    kv = random_fp8((16384, 512), gen)
    ids = torch.randint(
        len(kv), (n, keys), device="cuda", dtype=torch.int32, generator=gen
    )
    ids = ids.sort(dim=1).values
    ids[1::2, ::7] = -1
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * keys
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids.flatten(), qs, ks)
    assert torch.equal(out[:, :16], out[:, 16:])
    assert torch.equal(lse[:, :16], lse[:, 16:])


def test_pp_rollback_at_tail(pp):
    gen = torch.Generator(device="cuda").manual_seed(1765)
    q = torch.zeros((BATCH, 32, 512), dtype=torch.float32, device="cuda")
    q[:, :16, 0] = 4
    q[:, 16:, 0] = 3
    q = q.to(FP8)
    kv = random_fp8((4, 512), gen).float()
    kv[:, 0] = torch.tensor([0, 64, 80, -64], dtype=torch.float32, device="cuda")
    kv = kv.to(FP8)
    peak = torch.zeros(512, dtype=torch.int32, device="cuda")
    peak[131], peak[209] = 1, 2  # Each group requests rollback.
    late_seed = torch.full((193,), -1, dtype=torch.int32, device="cuda")
    late_seed[-1] = 3
    rows = [peak, late_seed]
    for n in (129, 193):
        tail = torch.zeros(n, dtype=torch.int32, device="cuda")
        tail[-1] = 2
        rows.append(tail)
    ptr, idx = csr(rows, BATCH)
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, idx, qs, ks)
    assert_reference(q, kv, rows, qs, ks, out, lse)


@pytest.mark.parametrize("kv_splits", [1, 2])
def test_pp_repeated_band_rollback(pp, kv_splits):
    # Exactly one of the four waves sees the new maximum in each tile.
    # Rotate its owner; the other waves must use the same rollback generation.
    n, tiles = 8, 32
    gen = torch.Generator(device="cuda").manual_seed(72719)
    rows = torch.arange(n, device="cuda")
    q = torch.zeros((n, 32, 512), device="cuda")
    q[rows, 3 * rows, 0] = 4
    q = q.to(FP8)
    kv = random_fp8((16, 512), gen).float()
    kv[:, 0] = 16 * torch.arange(16, device="cuda")
    kv = kv.to(FP8)
    ids = torch.zeros((n, tiles, 64), device="cuda", dtype=torch.int32)
    for tile in range(2, tiles):
        epoch, band = divmod(tile, 2)
        owner = (rows + epoch + band) % 4
        ids[rows, tile, 16 * owner + (rows + epoch) % 16] = epoch
    ids = ids.flatten(1)
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * ids.shape[1]
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids.flatten(), qs, ks, kv_splits=kv_splits)
    assert_reference(q, kv, ids, qs, ks, out, lse)


@pytest.mark.parametrize("kv_splits", [1, 2])
def test_pp_masked_rollback_v_columns(pp, kv_splits):
    # One band contains both an invalid ID and a new maximum. The V columns
    # are identical within each key, but differ between keys and tiles.
    n, tiles = 8, 32
    rows = torch.arange(n, device="cuda")
    keys = torch.arange(16, dtype=torch.float32, device="cuda")
    kv = (keys - 7).unsqueeze(1).expand(-1, 512).clone()
    kv[:, 0] = 16 * keys
    q = torch.zeros((n, 32, 512), device="cuda")
    q[rows, 3 * rows, 0] = 4
    q, kv = q.to(FP8), kv.to(FP8)
    ids = torch.zeros((n, tiles, 64), device="cuda", dtype=torch.int32)
    for tile in range(2, tiles):
        epoch, band = divmod(tile, 2)
        owner = (rows + epoch + band) % 4
        offset = 16 * owner + (rows + epoch) % 16
        ids[rows, tile, offset] = epoch
        ids[rows, tile, offset ^ 1] = -1 if band else len(kv)
    ids = ids.flatten(1)
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * ids.shape[1]
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids.flatten(), qs, ks, kv_splits=kv_splits)
    assert torch.equal(out[:, :, 1:], out[:, :, 1:2].expand_as(out[:, :, 1:]))
    assert_reference(q, kv, ids, qs, ks, out, lse)


@pytest.mark.parametrize("kv_splits", [2, 4, 8, 16, 32])
def test_pp_split_ragged(pp, kv_splits):
    gen = torch.Generator(device="cuda").manual_seed(1967)
    counts = [0, 1, 63, 64, 65, 191, 257, 2051]
    q = random_fp8((len(counts), 32, 512), gen)
    kv = random_fp8((4096, 528), gen)[:, :512]
    rows = []
    for n in counts:
        ids = torch.randint(
            len(kv), (n,), device="cuda", dtype=torch.int32, generator=gen
        )
        ids[1::7] = -1
        ids[2::19] = len(kv)
        if n == 64:
            ids.fill_(-1)
        rows.append(ids)
    ptr, idx = csr(rows, len(rows))
    qs, ks = scales(0.75, 1.25)
    out = torch.full_like(q, float("nan"), dtype=torch.bfloat16)
    actual, lse = pp(q, kv, ptr, idx, qs, ks, out=out, kv_splits=kv_splits)
    assert actual is out
    assert_reference(q, kv, rows, qs, ks, out, lse)


def test_pp_split_empty_list(pp):
    q = torch.zeros((1, 32, 512), device="cuda", dtype=torch.float32).to(FP8)
    kv = torch.full((64, 512), 0x38, device="cuda", dtype=torch.uint8)
    ptr = torch.zeros(2, device="cuda", dtype=torch.int32)
    ids = torch.empty(0, device="cuda", dtype=torch.int32)
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids, qs, ks, kv_splits=32)
    assert torch.count_nonzero(out) == 0
    assert torch.isneginf(lse).all()


@pytest.mark.parametrize(
    "stride,batch,kv_splits", [(512, BATCH, None), (528, 2049, None), (528, 5, 8)]
)
def test_pp_5gib_pool(pp, stride, batch, kv_splits):
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("5 GiB KV pool does not fit")
    slots = (5 << 30) // stride
    gen = torch.Generator(device="cuda").manual_seed(5941 + stride)
    backing = torch.empty((slots, stride), dtype=torch.uint8, device="cuda")
    kv = backing[:, :512].view(FP8)
    backing[0].fill_(0x7F)  # Detect an invalid gather from slot zero.
    near, far = 7, (1 << 32) // stride + 7
    values = random_fp8((64, 512), gen).view(torch.uint8)
    backing[near : near + 32, :512].copy_(values[:32])
    backing[far : far + 32, :512].copy_(values[32:])
    q = random_fp8((batch, 32, 512), gen)
    # 2049 rows of 2304 entries select the wide mixed cache policy.
    ids = torch.full((batch, 2304), -1, dtype=torch.int32, device="cuda")
    for i in (0, batch - 1):
        take = torch.randint(
            32, (2240,), device="cuda", dtype=torch.int32, generator=gen
        )
        take[::2] += far
        take[1::2] += near
        take[2::7] = -1
        take[3::19] = len(kv)
        ids[i, : take.numel()] = take
    ids[0, -128:] = -1
    ptr = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * ids.shape[1]
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids.flatten(), qs, ks, kv_splits=kv_splits)
    assert_reference(q, kv, ids, qs, ks, out, lse, sample=(0, batch - 1))
    assert torch.count_nonzero(out[1:-1]) == 0
    assert torch.isneginf(lse[1:-1]).all()


@pytest.mark.parametrize("kv_splits", [None, 8])
def test_pp_graph_replay(pp, kv_splits):
    batch = BATCH if kv_splits is None else 1
    q = torch.zeros((batch, 32, 512), dtype=torch.float32, device="cuda").to(FP8)
    v = torch.arange(1, 5, dtype=torch.float32, device="cuda").repeat_interleave(128)
    kv = torch.stack((v, 2 * v)).to(FP8)
    ptr = torch.full((batch + 1,), 192, device="cuda", dtype=torch.int32)
    ptr[0] = 0
    ids = torch.full((321,), -1, device="cuda", dtype=torch.int32)
    ids[0] = 0
    qs, ks = scales()
    out = torch.empty_like(q, dtype=torch.bfloat16)

    pp(q, kv, ptr, ids, qs, ks, out=out, return_lse=False, kv_splits=kv_splits)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, lse = pp(
            q, kv, ptr, ids, qs, ks, out=out, return_lse=False, kv_splits=kv_splits
        )
    assert result is out and lse is None
    graph.replay()
    expected = v.to(out.dtype).expand_as(out[0])
    torch.testing.assert_close(out[0], expected, rtol=0, atol=0)

    ids[0] = -1
    ids[-1] = 1
    ptr[1:].fill_(ids.numel())
    ks.fill_(1.5)
    out.fill_(float("nan"))
    graph.replay()
    expected = (3 * v).to(out.dtype).expand_as(out[0])
    torch.testing.assert_close(out[0], expected, rtol=0, atol=0)
    assert torch.count_nonzero(out[1:]) == 0


@pytest.mark.parametrize("tensor", ["q", "kv", "out"])
def test_pp_unaligned_storage(gfx950, tensor):
    from aiter.ops.asm import mla_pp

    def allocate(name, shape, dtype):
        buf = torch.empty(torch.Size(shape).numel() + 1, dtype=dtype, device="cuda")
        if tensor == name:
            # DLPack exposes the shifted pointer with storage_offset() == 0.
            view = torch.from_dlpack(buf[1:])
            assert view.storage_offset() == 0 and view.data_ptr() % 16
        else:
            view = buf[:-1]
        return view.view(shape)

    q = allocate("q", (1, 32, 512), torch.uint8).view(FP8)
    kv = allocate("kv", (64, 512), torch.uint8).view(FP8)
    out = allocate("out", q.shape, torch.bfloat16)
    ptr = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    idx = torch.arange(64, device="cuda", dtype=torch.int32)
    assert mla_pp.try_mla_pp(q, kv, ptr, idx, *scales(), out, False, SCALE, 1) is None


@pytest.mark.parametrize("kv_splits", [None, 3, 1])
def test_pp_fallback(gfx950, monkeypatch, tmp_path, kv_splits):
    from aiter.ops.asm import mla_pp

    if kv_splits == 1:
        # A valid split plan must fall back on a Triton-only installation.
        monkeypatch.setattr(mla_pp, "_CODE_OBJECT", str(tmp_path / "missing.co"))

    def unexpected_launch(*args):
        pytest.fail("PP must not launch on the fallback path")

    monkeypatch.setattr(mla_pp, "_launch_op", unexpected_launch)
    q = torch.zeros((1, 32, 512), device="cuda", dtype=torch.float32).to(FP8)
    kv = torch.full((64, 512), 0x38, device="cuda", dtype=torch.uint8)
    ptr = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    idx = torch.arange(64, device="cuda", dtype=torch.int32)
    qs, ks = scales()
    monkeypatch.delenv("AITER_SPARSE_MLA_PP", raising=False)
    base, _ = run(q, kv, ptr, idx, qs, ks, has_invalid=False, kv_splits=kv_splits)
    monkeypatch.setenv("AITER_SPARSE_MLA_PP", "1")
    actual, _ = run(q, kv, ptr, idx, qs, ks, has_invalid=False, kv_splits=kv_splits)
    torch.testing.assert_close(actual, base, rtol=0, atol=0)
