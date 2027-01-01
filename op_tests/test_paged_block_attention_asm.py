# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""paged_block_attention_asm against a torch reference.

As a script it runs the tests, or with --bench prints the graph-replay time per call:
    python op_tests/test_paged_block_attention_asm.py --bench --batch 1 8 64
"""

import argparse
import statistics
import sys

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import paged_block_attention as impl

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_gfx_runtime() != "gfx1250"
    or not aiter.is_gfx1250_asm_supported(),
    reason="the asm kernels need gfx1250 B0 or later",
)

_ROWS, _Q_HEADS, _KV_HEADS, _DIM, _PAGE, _WINDOW = 8, 16, 2, 128, 64, 2048
_EDGE_LENS = [0, 1, 7, 8, 63, 64, 65, 129, 2039, 2040, 2047, 2048, 2049, 4097, 100003]


def _inputs(prefix_lens, max_pages=None, window=_WINDOW):
    """Random inputs. Cache rows and table entries that no request owns are NaN and
    -1, so a read of them fails the comparison."""
    batch = len(prefix_lens)
    opts = {"dtype": torch.bfloat16, "device": "cuda"}
    owned = [(n + _PAGE - 1) // _PAGE for n in prefix_lens]
    max_pages = max_pages or max(max(owned), 1)
    # Only the pages that a window can reach get storage.
    reach = [max(n - window + 1, 0) // _PAGE for n in prefix_lens]
    total = sum(o - r for o, r in zip(owned, reach))
    pages = torch.randperm(total + 1, dtype=torch.int32, device="cuda")
    caches = torch.full((2, total + 1, _PAGE, _KV_HEADS, _DIM), torch.nan, **opts)
    tables = torch.full((batch, max_pages), -1, dtype=torch.int32, device="cuda")
    used = 0
    for b, n in enumerate(prefix_lens):
        ids = pages[used : used + owned[b] - reach[b]]
        used += len(ids)
        tables[b, reach[b] : owned[b]] = ids
        for i, page in enumerate(ids.tolist()):
            live = min(n - (reach[b] + i) * _PAGE, _PAGE)
            caches[:, page, :live] = torch.randn(2, live, _KV_HEADS, _DIM, **opts)

    # q, k and v are slices of one QKV projection, as in the model.
    qkv = torch.randn(batch * _ROWS, _Q_HEADS + 2 * _KV_HEADS, _DIM, **opts)
    qkv[:, :_Q_HEADS] *= 2
    q, k, v = qkv.split([_Q_HEADS, _KV_HEADS, _KV_HEADS], dim=1)
    starts = torch.tensor(prefix_lens, dtype=torch.int32, device="cuda")
    positions = starts[:, None] + torch.arange(_ROWS, dtype=torch.int32, device="cuda")
    return {
        "q": q,
        "k": k,
        "v": v,
        "k_cache": caches[0],
        "v_cache": caches[1],
        "prefix_lens": positions.flatten()[::_ROWS],
        "block_tables": tables,
    }


def _reference(
    q,
    k,
    v,
    k_cache,
    v_cache,
    prefix_lens,
    block_tables,
    window=_WINDOW,
    scale=_DIM**-0.5,
):
    out = []
    for b, prefix in enumerate(prefix_lens.tolist()):
        block = slice(b * _ROWS, (b + 1) * _ROWS)
        for r in range(_ROWS):
            pos = torch.arange(max(prefix + r - window + 1, 0), prefix, device=q.device)
            page = block_tables[b, pos // _PAGE].long()
            keys = torch.cat([k_cache[page, pos % _PAGE], k[block]]).float()
            values = torch.cat([v_cache[page, pos % _PAGE], v[block]]).float()
            query = q[b * _ROWS + r].float().view(_KV_HEADS, -1, _DIM)
            scores = torch.einsum("hgd,khd->hgk", query, keys) * scale
            out.append(torch.einsum("hgk,khd->hgd", scores.softmax(-1), values))
    return torch.stack(out).flatten(1, 2)


def _check(inputs):
    got = aiter.paged_block_attention_asm(**inputs, window=_WINDOW)
    torch.testing.assert_close(
        got.float(), _reference(**inputs), atol=0.012, rtol=0.012
    )


# Both sides of each dispatch limit and all four tails of the unsplit WG permutation.
@pytest.mark.parametrize(
    "batch", [1, 2, 3, 8, 9, 16, 17, 18, 19, 20, 64, 65, 127, 128, 129]
)
def test_matches_reference(batch):
    torch.manual_seed(batch)
    if batch < 8:
        # Small batches cannot hold all edge lengths at once.
        for start in range(0, len(_EDGE_LENS), batch):
            _check(_inputs((_EDGE_LENS * 2)[start : start + batch]))
    else:
        _check(_inputs([_EDGE_LENS[i % len(_EDGE_LENS)] for i in range(batch)]))


@pytest.mark.parametrize("batch", [2, 5, 16, 17])
@pytest.mark.parametrize("window, scale", [(8, 0.05), (101, 0.02), (3000, 0.12)])
def test_window_and_scale(batch, window, scale):
    torch.manual_seed(batch)
    lens = [(97 + 611 * i) % 7000 for i in range(batch)]
    inputs = _inputs(lens, window=window)
    got = aiter.paged_block_attention_asm(**inputs, window=window, softmax_scale=scale)
    expected = _reference(**inputs, window=window, scale=scale)
    torch.testing.assert_close(got.float(), expected, atol=0.012, rtol=0.012)


@pytest.mark.parametrize("batch", [1, 16, 64])
def test_block_is_bidirectional_and_window_moves_with_row(batch):
    # Zero logits make each output the mean of its visible values.
    inputs = _inputs([_WINDOW - 1] * batch)
    for name in ("q", "k", "v", "k_cache", "v_cache"):
        inputs[name] = torch.zeros_like(inputs[name])

    # Only the last row of the block has a value: a causal mask hides it.
    inputs["v"][_ROWS - 1 :: _ROWS] = 1024.0
    got = aiter.paged_block_attention_asm(**inputs, window=_WINDOW)
    visible = _WINDOW + _ROWS - 1 - torch.arange(_ROWS, device="cuda")
    expected = (1024.0 / visible).repeat(batch)[:, None, None].expand_as(got)
    torch.testing.assert_close(got.float(), expected, atol=0, rtol=0.005)

    # Only the oldest key has a value: it is in the window of row 0 only.
    inputs["v"].zero_()
    inputs["v_cache"][inputs["block_tables"][:, 0].long(), 0] = 1024.0
    got = aiter.paged_block_attention_asm(**inputs, window=_WINDOW)
    expected = torch.zeros_like(got, dtype=torch.float32)
    expected[::_ROWS] = 1024.0 / visible[0]
    torch.testing.assert_close(got.float(), expected, atol=0, rtol=0.005)


@pytest.mark.parametrize("batch", [1, 16, 33, 128])
def test_scores_rise_along_the_prefix(batch):
    # The maximum grows by far more than exp2 of FP32 can hold: the kernels must move
    # the reference of the running softmax.
    torch.manual_seed(batch)
    lens = [_WINDOW + 5 + 33 * i for i in range(batch)]
    inputs = _inputs(lens)
    inputs["q"][:] = torch.linspace(-1, 1, _Q_HEADS, device="cuda")[:, None]
    inputs["k"][:] = 0
    for b, n in enumerate(lens):
        pos = torch.arange(n - _WINDOW, n, device="cuda")
        page = inputs["block_tables"][b, pos // _PAGE].long()
        rise = (0.13 * (pos - pos[0])).to(torch.bfloat16)
        inputs["k_cache"][page, pos % _PAGE] = rise[:, None, None]
    _check(inputs)


def test_graph_replay_reads_new_lengths():
    torch.manual_seed(7)
    lens = [[0, 2049, 65, 300], [4097, 3, 2040, 64]]
    first, second = (_inputs(n, max_pages=65) for n in lens)
    pages = max(first["k_cache"].shape[0], second["k_cache"].shape[0])
    live = {
        name: t.new_zeros((pages, *t.shape[1:])) if "cache" in name else t.clone()
        for name, t in first.items()
    }

    def load(inputs):
        for name, t in inputs.items():
            live[name][: t.shape[0]].copy_(t)

    load(first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = aiter.paged_block_attention_asm(**live, window=_WINDOW)
    for inputs in (second, first, second):
        load(inputs)
        graph.replay()
        torch.testing.assert_close(
            out.float(), _reference(**inputs), atol=0.012, rtol=0.012
        )


def test_rejects_unpadded_split_counters(monkeypatch):
    inputs = _inputs([2049])
    counters = impl._get_counters(inputs["q"].device)
    monkeypatch.setattr(
        impl, "_get_counters", lambda device: counters[: impl._WAVES_PER_REQUEST]
    )
    with pytest.raises(RuntimeError, match="counters is too small"):
        aiter.paged_block_attention_asm(**inputs)


@pytest.fixture
def launched_counters(monkeypatch):
    """The split counters of each launch, in order."""
    seen, launch = [], impl._paged_block_attention_asm

    def spy(*args):
        seen.append(args[9])
        launch(*args)

    monkeypatch.setattr(impl, "_paged_block_attention_asm", spy)
    return seen


def test_overlapping_launches_have_their_own_counters(launched_counters):
    # Splits that count on the same words merge too early.
    inputs = _inputs([3000, 70])
    expected = aiter.paged_block_attention_asm(**inputs)
    side = torch.cuda.Stream()
    graphs, outs = [], []
    for _ in range(2):
        graphs.append(torch.cuda.CUDAGraph())
        with torch.cuda.graph(graphs[-1]):
            outs.append(aiter.paged_block_attention_asm(**inputs))
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                outs.append(aiter.paged_block_attention_asm(**inputs))
            outs.append(aiter.paged_block_attention_asm(**inputs))
            torch.cuda.current_stream().wait_stream(side)
    eager, *captured = launched_counters
    addresses = [c.data_ptr() for c in captured]
    assert addresses[0] == addresses[2] and addresses[3] == addresses[5]
    owners = {eager.data_ptr(), *addresses[:2], *addresses[3:5]}
    assert len(owners) == 5
    for _ in range(3):
        for graph in graphs:
            graph.replay()
        assert all(torch.equal(out, expected) for out in outs)
    assert not any(c.any() for c in launched_counters)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_capture_is_checked_on_the_device_of_q(launched_counters):
    inputs = {name: t.to("cuda:1") for name, t in _inputs([3000, 70]).items()}
    stream = torch.cuda.Stream(device="cuda:1")
    with torch.cuda.stream(stream):
        expected = aiter.paged_block_attention_asm(**inputs)
    graph = torch.cuda.CUDAGraph()
    capture = torch.cuda.graph(graph, stream=stream)
    with torch.cuda.device(1), capture, torch.cuda.device(0):
        out = aiter.paged_block_attention_asm(**inputs)
    with torch.cuda.device(1):
        graph.replay()
    torch.cuda.synchronize(1)
    assert torch.equal(out, expected)
    eager, captured = launched_counters
    assert captured.data_ptr() != eager.data_ptr()


def _bench(batch, prefix, calls):
    """Median microseconds per call. Each call of a replay has its own caches."""
    base = _inputs([prefix + 37 * i for i in range(batch)])
    pool = [{name: t.clone() for name, t in base.items()} for _ in range(calls)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for inputs in pool:
            aiter.paged_block_attention_asm(**inputs, window=_WINDOW)
    times = []
    for _ in range(12):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls)
    return statistics.median(times[2:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument(
        "--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16, 24, 32, 48, 64]
    )
    parser.add_argument("--prefix", type=int, default=50000)
    args = parser.parse_args()
    if not args.bench:
        raise SystemExit(pytest.main([__file__, "-v"]))
    if get_gfx_runtime() != "gfx1250" or not aiter.is_gfx1250_asm_supported():
        sys.exit("the asm kernels need gfx1250 B0 or later")
    for b in args.batch:
        calls = max(48, min(400, 1500 // b))
        print(f"batch {b:3d}: {_bench(b, args.prefix, calls):6.2f} us", flush=True)
