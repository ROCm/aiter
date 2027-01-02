# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test the gfx950 sparse MLA code object and its ASM dispatch directly."""

from itertools import accumulate

import pytest
import torch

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
def pp(gfx950):
    from aiter.ops.asm.mla_pp import try_mla_pp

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
        kv_splits=None,
        decode=False,
    ):
        result = try_mla_pp(
            q, kv, ptr, idx, qs, ks, out, return_lse, SCALE, kv_splits, decode=decode
        )
        assert result is not None
        return result

    return run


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


def assert_reference(q, kv, rows, qs, ks, out, lse, sample=None):
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert lse.dtype == torch.float32 and lse.shape == q.shape[:2]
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


def test_pp_auto_splits():
    from aiter.ops.asm.mla_pp import _auto_splits

    for n, expected in (
        (1, 16),
        (8, 16),
        (9, 8),
        (16, 8),
        (17, 4),
        (64, 4),
        (65, 2),
        (128, 2),
        (129, 1),
        (512, 1),
        (16384, 1),
    ):
        assert _auto_splits(n, n * 2048) == expected
        assert _auto_splits(n, 0) == 1
        assert _auto_splits(n, n * 512) == min(expected, 4)
        assert _auto_splits(n, n * 2051, decode=True) == expected

    for n, expected in (
        (1, 16),
        (6, 16),
        (7, 8),
        (20, 8),
        (21, 4),
        (56, 4),
        (57, 2),
        (112, 2),
        (113, 1),
        (512, 1),
    ):
        assert _auto_splits(n, n * 2048, decode=True) == expected
        assert _auto_splits(n, n * 128, decode=True) == 1


@pytest.mark.parametrize(
    "n,decode,pairs",
    [
        (256, False, 0),
        (256, True, 0),
        (257, False, 1),
        (257, True, 128),
        (384, False, 128),
        (384, True, 192),
        (511, True, 255),
        (512, False, 256),
        (513, True, 256),
        (769, False, 257),
        (1023, False, 511),
        (16384, False, 8192),
    ],
)
def test_pp_query_ownership(pp, monkeypatch, n, decode, pairs):
    # Exactly one valid key in each row. Its four stripes encode the row
    # number, so a missed, duplicated or permuted output cannot pass.
    from aiter.ops.asm import mla_pp

    launch = mla_pp.launch_co
    plans = []

    def record(fn, grid, block, args):
        plans.append((grid[0], args.pairs, args.singles))
        launch(fn, grid, block, args)

    monkeypatch.setattr(mla_pp, "launch_co", record)
    rows = torch.arange(n, device="cuda", dtype=torch.int32)
    q = torch.zeros((n, 32, 512), device="cuda", dtype=FP8)
    values = torch.stack([1 + ((rows >> shift) & 15) for shift in (0, 4, 8, 12)], 1)
    kv = values.float().repeat_interleave(128, dim=1).to(FP8)
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * 193
    ids = torch.full((n, 193), -1, device="cuda", dtype=torch.int32)
    ids[rows, (rows * 17) % 193] = rows
    out = torch.full_like(q, float("nan"), dtype=torch.bfloat16)
    actual, lse = pp(q, kv, ptr, ids.flatten(), *scales(), out=out, decode=decode)
    assert plans == [(n - pairs, pairs, n - 2 * pairs)]
    assert actual is out
    assert torch.equal(out, kv.to(out.dtype)[:, None, :].expand_as(out))
    assert torch.count_nonzero(lse) == 0


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("mode", ["interleaved", "tail"])
def test_pp_masked_pairs_and_single(pp, decode, mode):
    # At 257 queries the same shape selects different grids. Both grids
    # contain a pair and an unpaired tail. Keep 1755 valid IDs per full row.
    gen = torch.Generator(device="cuda").manual_seed(257)
    n, keys = 257, 2048
    q = random_fp8((n, 32, 512), gen)
    kv = random_fp8((4096, 512), gen)
    ids = torch.randint(
        len(kv), (n, keys), device="cuda", dtype=torch.int32, generator=gen
    )
    if mode == "interleaved":
        ids[:, ::7] = -1
    else:
        ids[:, -293:] = -1
    ids[1].fill_(torch.iinfo(torch.int32).max)
    ids[-2].fill_(torch.iinfo(torch.int32).min)
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * keys
    qs, ks = scales()
    out, lse = pp(q, kv.view(torch.uint8), ptr, ids.flatten(), qs, ks, decode=decode)
    assert_reference(q, kv, ids, qs, ks, out, lse, sample=(0, 1, 2, 127, 128, 255, 256))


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


@pytest.mark.parametrize("shift", [0, 1])
def test_pp_prefill_id_ring(pp, shift):
    # Exercise the workgroup vote and the unaligned path that skips it.
    # Only the second query of a pair has invalid IDs at the ring boundary.
    gen = torch.Generator(device="cuda").manual_seed(9601)
    q = random_fp8((BATCH, 32, 512), gen)
    kv = random_fp8((4096, 512), gen)
    keys = 2048
    idx = torch.randint(
        len(kv),
        (BATCH * keys + shift,),
        device="cuda",
        dtype=torch.int32,
        generator=gen,
    )[shift:]
    rows = idx.view(BATCH, keys)
    rows[1::4, 255::256] = -1
    rows[1::4, 256::256] = len(kv)
    rows[3::8, -1] = -1
    ptr = torch.arange(BATCH + 1, device="cuda", dtype=torch.int32) * keys
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, idx, qs, ks)
    assert_reference(q, kv, rows, qs, ks, out, lse, sample=(0, 1, 2, 3, 510, 511))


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


@pytest.mark.parametrize("batch", [256, BATCH])
def test_pp_rollback_at_tail(pp, batch):
    gen = torch.Generator(device="cuda").manual_seed(1765)
    q = torch.zeros((batch, 32, 512), dtype=torch.float32, device="cuda")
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
    ptr, idx = csr(rows, batch)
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
@pytest.mark.parametrize("decode", [False, True])
def test_pp_split_ragged(pp, kv_splits, decode):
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
    actual, lse = pp(
        q, kv, ptr, idx, qs, ks, out=out, kv_splits=kv_splits, decode=decode
    )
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


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("kv_splits", [None, 1])
def test_pp_4gib_boundary(pp, monkeypatch, decode, kv_splits):
    """Read the last 512 bytes at 4 GiB and the first row beyond it."""
    from aiter.ops.asm import mla_pp

    if torch.cuda.mem_get_info()[0] < 5 << 30:
        pytest.skip("4 GiB boundary test does not fit")
    resolve = mla_pp.get_function
    symbols = []

    def record(path, symbol, device):
        symbols.append(symbol)
        return resolve(path, symbol, device)

    monkeypatch.setattr(mla_pp, "get_function", record)
    # Seven rows select 16 splits for prefill but only eight for decode.
    n, keys = 7, 2048
    q = torch.zeros((n, 32, 512), device="cuda", dtype=FP8)
    ptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * keys
    ids = torch.full((n, keys), -1, device="cuda", dtype=torch.int32)
    pool = torch.empty(((1 << 23) + 1, 512), device="cuda", dtype=FP8)
    pool.view(torch.uint8)[0].fill_(0x7F)
    pool[-2:].copy_(
        torch.arange(1024, device="cuda").remainder(7).view(2, 512).float().to(FP8)
    )
    for kv, width in ((pool[:-1], ""), (pool, "_wide")):
        ids[:, -1] = len(kv) - 1
        symbols.clear()
        out, lse = pp(
            q, kv, ptr, ids.flatten(), *scales(), kv_splits=kv_splits, decode=decode
        )
        name = ("pp_decode" if decode else "pp_prefill") + width
        if kv_splits is None:
            assert symbols == [
                name + "_split",
                "mla_pp_merge_8" if decode else "mla_pp_merge_16",
            ]
        else:
            assert symbols == [name]
        assert torch.equal(out, kv[-1].bfloat16().expand_as(out))
        assert torch.count_nonzero(lse) == 0


@pytest.mark.parametrize(
    "stride,batch,kv_splits,keys",
    [
        (512, BATCH, None, 2048),
        (528, 2049, None, 2304),
        (528, 5, 8, 2176),
        (512, 257, None, 2051),
    ],
)
@pytest.mark.parametrize("decode", [False, True])
def test_pp_5gib_pool(pp, stride, batch, kv_splits, keys, decode):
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
    # Check rows on both sides of 4 GiB in the same query. A truncated
    # address can read the wrong row without a memory fault.
    ids = torch.full((batch, keys), -1, dtype=torch.int32, device="cuda")
    for i in (0, batch - 1):
        take = torch.randint(
            32, (keys,), device="cuda", dtype=torch.int32, generator=gen
        )
        take[::2] += far
        take[1::2] += near
        take[2::7] = -1
        take[3::19] = len(kv)
        ids[i] = take
    ids[0, -128:] = -1
    ids[-1, -1] = far
    ptr = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * ids.shape[1]
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, ids.flatten(), qs, ks, kv_splits=kv_splits, decode=decode)
    assert_reference(q, kv, ids, qs, ks, out, lse, sample=(0, batch - 1))
    assert torch.count_nonzero(out[1:-1]) == 0
    assert torch.isneginf(lse[1:-1]).all()


@pytest.mark.parametrize(
    "batch,kv_splits", [(1, 8), (256, None), (257, None), (BATCH, None)]
)
@pytest.mark.parametrize("decode", [False, True])
def test_pp_graph_replay(pp, batch, kv_splits, decode):
    q = torch.zeros((batch, 32, 512), dtype=torch.float32, device="cuda").to(FP8)
    v = torch.arange(1, 5, dtype=torch.float32, device="cuda").repeat_interleave(128)
    kv = torch.stack((v, 2 * v)).to(FP8)
    ptr = torch.full((batch + 1,), 192, device="cuda", dtype=torch.int32)
    ptr[0] = 0
    ids = torch.full((321,), -1, device="cuda", dtype=torch.int32)
    ids[0] = 0
    qs, ks = scales()
    out = torch.empty_like(q, dtype=torch.bfloat16)

    options = {
        "out": out,
        "return_lse": False,
        "kv_splits": kv_splits,
        "decode": decode,
    }
    pp(q, kv, ptr, ids, qs, ks, **options)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, lse = pp(q, kv, ptr, ids, qs, ks, **options)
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


@pytest.mark.parametrize("kv_splits", [1, 4])
def test_pp_reject_output_alias(pp, kv_splits):
    out = torch.empty((1, 32, 512), device="cuda", dtype=torch.bfloat16)
    q = out.view(FP8).flatten()[: out.numel()].view(out.shape)
    kv = torch.empty((64, 512), dtype=FP8, device="cuda")
    ptr = torch.zeros(2, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        pp(q, kv, ptr, ptr[:0], *scales(), out=out, kv_splits=kv_splits)


def test_pp_unsupported_inputs(gfx950, monkeypatch, tmp_path):
    from aiter.ops.asm import mla_pp

    def unexpected(*args):
        pytest.fail("Unsupported input reached the code object")

    monkeypatch.setattr(mla_pp, "get_function", unexpected)
    q = torch.empty((513, 32, 512), device="cuda", dtype=FP8)
    kv = torch.empty((64, 512), device="cuda", dtype=FP8)
    ptr = torch.zeros(514, device="cuda", dtype=torch.int32)
    ids = ptr[:0]
    qs, ks = scales()
    valid = {
        "q": q,
        "kv": kv,
        "indptr": ptr,
        "indices": ids,
        "q_scale": qs,
        "kv_scale": ks,
        "out": None,
        "return_lse": False,
        "scale": SCALE,
    }
    for change in (
        {"q": q[:, :16]},
        {"q": q.bfloat16()},
        {"kv": kv[:, :-1]},
        {"q": q[:0]},
        {"kv": kv[:1].expand_as(kv)},
        {"indices": ptr[::2]},
        {"q_scale": qs.cpu()},
        {"indptr": ptr.long()},
        {"indices": ids.long()},
        {"kv_scale": None},
        {"out": q},
        {"scale": 0.0},
        {"scale": float("nan")},
        {"kv_splits": 3},
        {"kv_splits": 2},
        {"kv_splits": True},
        {"decode": "false"},
    ):
        assert mla_pp.try_mla_pp(**(valid | change)) is None
    with monkeypatch.context() as patch:
        patch.setattr(mla_pp, "get_gfx_from_device", lambda device: "gfx942")
        assert mla_pp.try_mla_pp(**valid) is None
    monkeypatch.setattr(mla_pp, "_CODE_OBJECT", str(tmp_path / "missing.co"))
    assert mla_pp.try_mla_pp(**valid) is None


@pytest.mark.parametrize("splits", [1, 4])
def test_pp_compile(gfx950, splits):
    from aiter.ops.asm.mla_pp import try_mla_pp

    run = torch.compile(try_mla_pp, backend="eager", fullgraph=True)
    q = torch.zeros((1, 32, 512), device="cuda", dtype=FP8)
    kv = torch.ones((2, 512), device="cuda").to(FP8)
    ptr = torch.tensor([0, 512], device="cuda", dtype=torch.int32)
    ids = torch.zeros(512, device="cuda", dtype=torch.int32)
    qs, ks = scales()
    out = torch.empty_like(q, dtype=torch.bfloat16)
    result, lse = run(q, kv, ptr, ids, qs, ks, None, True, SCALE, splits)
    assert torch.all(result == 1) and torch.isfinite(lse).all()
    for shift in (0, 1):
        buf = torch.empty(kv.numel() + shift, dtype=torch.uint8, device="cuda")
        rows = torch.from_dlpack(buf[shift:]).view(FP8).view_as(kv)
        rows.copy_(kv)
        ks.fill_(shift + 1)
        result, lse = run(q, rows, ptr, ids, qs, ks, out, False, SCALE, splits)
        assert result is out and lse is None and torch.all(result == shift + 1)
    alias = out.view(FP8).flatten()[: q.numel()].view_as(q)
    with pytest.raises(ValueError, match="overlap"):
        run(alias, kv, ptr, ids, qs, ks, out, False, SCALE, splits)


def test_pp_compile_missing_object(gfx950, monkeypatch, tmp_path):
    from aiter.ops.asm import mla_pp

    monkeypatch.setattr(mla_pp, "_CODE_OBJECT", str(tmp_path / "missing.co"))
    run = torch.compile(mla_pp.try_mla_pp, backend="eager", fullgraph=True)
    q = torch.zeros((1, 32, 512), device="cuda", dtype=FP8)
    kv = q[0]
    ptr = torch.zeros(2, device="cuda", dtype=torch.int32)
    assert run(q, kv, ptr, ptr[:0], *scales(), None, False, SCALE) is None


if __name__ == "__main__":
    # The AITER CI runner executes top-level op tests as Python scripts.
    raise SystemExit(pytest.main(["-q", __file__]))
