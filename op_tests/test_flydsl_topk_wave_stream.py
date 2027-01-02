# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The one-wave-per-row stable decode top-k (gfx1250) through flydsl_radix_topk_one_block:
the columns, in the order, of a torch stable sort and of the block radix kernel it stands
in for, whatever the scores; and which calls take it.

    python3 op_tests/test_flydsl_topk_wave_stream.py
"""

from unittest.mock import patch

import pytest
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.kernels.topk import topk_per_row_wave_stream as wave_stream
from aiter.ops.flydsl.topk.topk_per_row import flydsl_radix_topk_one_block

SERVED = torch.cuda.is_available() and get_gfx_runtime() == "gfx1250"
pytestmark = pytest.mark.skipif(not SERVED, reason="gfx1250 only")

K = 512
ROWS = wave_stream._MIN_ROWS_PER_CU * get_cu_num() if SERVED else 0


def _topk(
    logits, lengths, *, starts=None, next_n=1, stable=True, values=None, out=None
):
    rows = logits.shape[0]
    if out is None:
        out = torch.full((rows, K), -7, dtype=torch.int32, device="cuda")
    flydsl_radix_topk_one_block(
        logits,
        starts,
        lengths,
        out,
        values,
        rows,
        logits.stride(0),
        1,
        K,
        stable,
        is_decode=True,
        next_n=next_n,
        packed_rows=starts is not None,
        plane_width=logits.shape[1],
    )
    return out


def _spy():
    build = wave_stream.build_topk_per_row_wave_stream_module
    return patch.object(
        wave_stream, "build_topk_per_row_wave_stream_module", wraps=build
    )


def _reference(logits, lengths):
    """Largest first, the lower column among equals; then the columns ascending."""
    bits = logits.contiguous().view(torch.int32)
    key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = torch.where(logits.isnan(), torch.full_like(key, 0x7FFFFFFF), key).long()
    live = torch.arange(logits.shape[1], device="cuda")[None] < lengths[:, None]
    key = torch.where(live, key, -(1 << 40))
    top = key.sort(dim=1, descending=True, stable=True).indices[:, :K]
    top = torch.where(live.gather(1, top), top, 1 << 30).sort(dim=1).values
    return torch.where(top == 1 << 30, -1, top).to(torch.int32)


def _scores(kind, rows, width):
    x = torch.rand(rows, width, device="cuda")
    ramp = torch.arange(width, device="cuda") / width * 4
    if kind == "zeros":  # fewer positive scores than k
        return torch.where(x < 0.99, 0.0, x)
    if kind == "equal":
        return torch.zeros_like(x)
    if kind == "levels":
        return (x * 40).floor()
    if kind == "rising":
        return x + ramp
    if kind == "falling":
        return x - ramp
    if kind == "burst":  # all of a row's best scores where no sample may fall
        x[:, width // 2 : width // 2 + 700] += 1
        return x
    if kind == "special":
        x = torch.randn(rows, width, device="cuda")
        x[:, ::7] = float("nan")
        x[: rows // 2, ::3] = -float("inf")
        x[:, 5::11] = -0.0
        x[:, 6::11] = 0.0
        return x
    return x


def _lengths(kind, rows, width):
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    if kind == "full":
        return torch.full_like(row, width)
    if kind == "ragged":  # 0 columns to all
        return (row * 37) % (width + 1)
    return K - 20 + row % 600  # around k and around whole steps


@pytest.mark.parametrize("lengths", ["full", "ragged", "around k"])
@pytest.mark.parametrize(
    "scores",
    ["random", "zeros", "equal", "levels", "rising", "falling", "burst", "special"],
)
@pytest.mark.parametrize("width, padding", [(4099, 61), (9000, 56), (42001, 0)])
def test_against_torch(width, padding, scores, lengths):
    torch.manual_seed(0)
    plane = torch.full((ROWS, width + padding), 9.0, device="cuda")
    plane[:, :width] = _scores(scores, ROWS, width)
    logits, n = plane[:, :width], _lengths(lengths, ROWS, width)
    starts = torch.arange(ROWS, device="cuda", dtype=torch.int32) * logits.stride(0)
    with _spy() as launcher:
        packed = _topk(logits, n, starts=starts)
        plain = _topk(logits, n)
        assert launcher.call_count == 2
    sampled = slice(None, None, 5)
    assert torch.equal(packed[sampled], _reference(logits[sampled], n[sampled]))
    assert torch.equal(plain, packed)
    with patch.object(wave_stream, "serves", lambda *a: False):
        assert torch.equal(_topk(logits, n, starts=starts), packed)


def test_qsa_prefill_call():
    """A slice of the QSA prefill indexer, captured and replayed: rows padded to 64
    columns, int32 row offsets, causal lengths, the first rows of a reused buffer."""
    torch.manual_seed(1)
    rows, width = 7008, 19096
    plane = torch.empty(rows, 19136, device="cuda")
    logits = plane[:, :width]
    logits.copy_(torch.randn(rows, 4, width, device="cuda").relu().sum(1) / 128**0.5)
    n = ((torch.arange(76384 - rows, 76384, device="cuda") + 1) // 4).to(torch.int32)
    offsets = torch.arange(rows, dtype=torch.int32, device="cuda") * plane.stride(0)
    out = torch.full((rows + 100, K), -7, dtype=torch.int32, device="cuda")
    _topk(logits, n, starts=offsets, out=out[:rows])
    want = out.clone()
    graph = torch.cuda.CUDAGraph()
    with _spy() as launcher, torch.cuda.graph(graph):
        _topk(logits, n, starts=offsets, out=out[:rows])
        assert launcher.called
    out.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)
    assert (out[rows:] == -7).all()
    assert torch.equal(out[:rows:50], _reference(logits[::50], n[::50]))


def test_requests_of_several_rows():
    """next_n rows a request, each one column longer than the one before."""
    logits = _scores("random", ROWS, 5000)
    ends = torch.randint(100, 5001, (ROWS // 4,), device="cuda", dtype=torch.int32)
    with _spy() as launcher:
        out = _topk(logits, ends, next_n=4)
        assert launcher.called
    n = (ends[:, None] - 3 + torch.arange(4, device="cuda")).flatten()
    assert torch.equal(out[::3], _reference(logits[::3], n[::3]))


def test_other_calls_keep_the_radix_kernel():
    logits = _scores("random", ROWS, 5000)
    n = _lengths("full", ROWS, 5000)
    values = torch.empty(ROWS, K, device="cuda")
    with _spy() as launcher:
        _topk(logits[: ROWS - 1], n[: ROWS - 1])
        _topk(logits[:, :4095], n.clamp(max=4095))
        _topk(logits, n, stable=False)
        _topk(logits, n, values=values)
        assert not launcher.called


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
