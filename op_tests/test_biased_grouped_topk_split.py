# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.topk import (
    MUSE_SPLIT_TOPK_ARCHS,
    biased_grouped_topk_hip,
    biased_grouped_topk_split,
)

_EXPERTS, _TOPK, _ROUTE_SCALE = 256, 8, 1.7


def _inputs(tokens, input_scale, pad=8):
    torch.manual_seed(0)
    storage = torch.randn(
        tokens, 2 * _EXPERTS + pad, dtype=torch.float32, device="cuda"
    )
    parts = storage[:, : 2 * _EXPERTS]
    bias = torch.randn(_EXPERTS, dtype=torch.float32, device="cuda") * 0.05
    bias[:32] = 0.5
    return parts, bias


def _two_step(parts, bias, input_scale):
    """The unfused form: add and scale the halves, then the existing top-k."""
    tokens = parts.shape[0]
    logits = (parts[:, :_EXPERTS] + parts[:, _EXPERTS:]) * input_scale
    weights = torch.empty(tokens, _TOPK, dtype=torch.float32, device="cuda")
    ids = torch.empty(tokens, _TOPK, dtype=torch.int32, device="cuda")
    biased_grouped_topk_hip(logits, bias, weights, ids, 1, 1, True, _ROUTE_SCALE)
    return logits, weights, ids


def _assert_tie_insensitive(logits, bias, ids, weights):
    """With input_scale 0 the 32 boosted experts tie exactly, so two kernels may
    pick different members of the tie. Check what is defined: the selected
    scores are the top-8 scores, and the weights are the renormalized sigmoids
    of the selected experts."""
    sig = torch.sigmoid(logits)
    score = sig + bias
    picked = score.gather(1, ids.long()).sort(1, descending=True).values
    best = score.topk(_TOPK, dim=1).values
    torch.testing.assert_close(picked, best, rtol=0, atol=0)
    assert all(len(set(r)) == _TOPK for r in ids.tolist()), "duplicate expert"
    s = sig.gather(1, ids.long())
    torch.testing.assert_close(
        weights, s / s.sum(1, keepdim=True) * _ROUTE_SCALE, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("tokens", [0, 1, 64, 4096])
@pytest.mark.parametrize("input_scale", [0.0, 2.75])
def test_biased_grouped_topk_split(tokens, input_scale):
    if not torch.cuda.is_available() or get_gfx_runtime() not in MUSE_SPLIT_TOPK_ARCHS:
        pytest.skip("gfx950 or gfx1250 required")

    parts, bias = _inputs(tokens, input_scale)
    logits, weights, ids = _two_step(parts, bias, input_scale)
    actual_weights, actual_ids = biased_grouped_topk_split(
        parts, bias, _TOPK, input_scale, _ROUTE_SCALE
    )
    if input_scale == 0.0:
        _assert_tie_insensitive(logits, bias, actual_ids, actual_weights)
        return
    torch.testing.assert_close(actual_ids, ids, rtol=0, atol=0)
    torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,valid", [(64, 0), (64, 37), (64, 64), (4096, 4095)])
def test_biased_grouped_topk_split_num_valid_rows(tokens, valid):
    """Graph-padded steps: rows at or past num_valid_rows get id -1 and weight 0,
    and real rows match the unpadded call exactly."""
    if not torch.cuda.is_available() or get_gfx_runtime() not in MUSE_SPLIT_TOPK_ARCHS:
        pytest.skip("gfx950 or gfx1250 required")

    parts, bias = _inputs(tokens, 2.75)
    count = torch.tensor([valid], dtype=torch.int32, device="cuda")
    weights, ids = biased_grouped_topk_split(
        parts, bias, _TOPK, 2.75, _ROUTE_SCALE, num_valid_rows=count
    )
    ref_weights, ref_ids = biased_grouped_topk_split(
        parts, bias, _TOPK, 2.75, _ROUTE_SCALE
    )
    torch.testing.assert_close(ids[:valid], ref_ids[:valid], rtol=0, atol=0)
    torch.testing.assert_close(weights[:valid], ref_weights[:valid], rtol=0, atol=0)
    assert bool((ids[valid:] == -1).all()), "padding rows must route to -1"
    assert bool((weights[valid:] == 0).all()), "padding rows must weigh 0"


def test_biased_grouped_topk_split_rejects_other_archs(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import aiter.ops.topk as topk_mod

    monkeypatch.setattr(topk_mod, "get_gfx_runtime", lambda: "gfx942")
    parts, bias = _inputs(1, 1.0)
    with pytest.raises(ValueError, match="gfx942"):
        topk_mod.biased_grouped_topk_split(parts, bias, _TOPK, 1.0, _ROUTE_SCALE)


def _bench(tokens_list):
    """Fused split top-k vs eager add/scale + the existing top-k, CUDA Graph timing."""
    import pandas as pd

    rows = []
    for tokens in tokens_list:
        parts, bias = _inputs(tokens, 2.75)

        def fused(parts=parts, bias=bias):
            biased_grouped_topk_split(parts, bias, _TOPK, 2.75, _ROUTE_SCALE)

        def two_step(parts=parts, bias=bias):
            _two_step(parts, bias, 2.75)

        row = {"tokens": tokens, "gfx": get_gfx_runtime()}
        for name, fn in (("two_step", two_step), ("fused", fused)):
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    fn()
            g.replay()
            torch.cuda.synchronize()
            t = []
            for _ in range(20):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                t.append(s.elapsed_time(e) * 1e3 / 20)
            row[f"{name} us"] = sorted(t)[len(t) // 2]
        row["change"] = f"{100 * (row['fused us'] / row['two_step us'] - 1):+.1f}%"
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Time the Muse split-logit top-k against add/scale + top-k"
    )
    parser.add_argument(
        "-t", "--tokens", type=int, nargs="+", default=[1, 16, 64, 1024, 4096, 16384]
    )
    _bench(parser.parse_args().tokens)
