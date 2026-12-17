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


@pytest.mark.parametrize("kv_splits,expected", [(None, 16), (1, 1), (4, 4)])
def test_pp_small_batch(pp, monkeypatch, kv_splits, expected):
    from aiter.ops.asm import mla_pp

    launch = mla_pp._launch_op
    plans = []

    def record(*args):
        plans.append(args[9] if len(args) > 9 else 1)
        return launch(*args)

    monkeypatch.setattr(mla_pp, "_launch_op", record)
    gen = torch.Generator(device="cuda").manual_seed(123)
    q = random_fp8((1, 32, 512), gen)
    kv = random_fp8((2048, 512), gen)
    rows = [torch.arange(2048, device="cuda", dtype=torch.int32)]
    ptr, idx = csr(rows, 1)
    qs, ks = scales()
    out, lse = pp(q, kv, ptr, idx, qs, ks, kv_splits=kv_splits)
    assert plans == [expected]
    assert_reference(q, kv, rows, qs, ks, out, lse)


@pytest.mark.parametrize("kv_splits", [None, 3, 1])
def test_pp_fallback(gfx950, monkeypatch, tmp_path, kv_splits):
    from aiter.ops.asm import mla_pp

    if kv_splits in (None, 1):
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
