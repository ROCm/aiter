# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""mhc_pre(deterministic=True): a token's outputs must be bitwise the same
whatever the batch it is in and from run to run. The default picks its split-K
from the token count, so the same token can round differently in another batch.

Run (the checks, then a latency sweep of the default and the deterministic path
that ends in a markdown table):
    python3 op_tests/test_mhc_pre_deterministic.py
    pytest op_tests/test_mhc_pre_deterministic.py -q
"""

import argparse

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mhc import mhc_pre
from aiter.test_common import run_perftest

SUPPORTED_GFX = ["gfx950", "gfx942"]
_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX,
    reason="mhc_pre needs gfx942 or gfx950",
)

# (hc_mult, hidden): the four-stream mHC of GLM-5.3-Flash and DeepSeek-V4-Flash.
SHAPES = [(4, 4096), (4, 7168)]


def _inputs(hc_mult, hidden, tokens, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    nmix = 2 * hc_mult + hc_mult * hc_mult
    residual = torch.randn(tokens, hc_mult, hidden, generator=g).to(torch.bfloat16)
    fn = torch.randn(nmix, hc_mult * hidden, generator=g) * 0.01
    hc_scale = torch.rand(3, generator=g)
    hc_base = torch.randn(nmix, generator=g) * 0.1
    return [t.cuda() for t in (residual, fn, hc_scale, hc_base)]


def _pre(residual, fn, hc_scale, hc_base, deterministic, norm_weight=None):
    return mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        norm_weight=norm_weight,
        deterministic=deterministic,
    )


def _norm_weight(hidden, seed=2):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (1.0 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).cuda()


@_SKIP
@pytest.mark.parametrize("hc_mult,hidden", SHAPES)
def test_rows_do_not_depend_on_the_batch(hc_mult, hidden):
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 4096)
    full = _pre(residual, fn, hc_scale, hc_base, True)
    # Token counts across the default's split-K choices, at several offsets.
    for m, offset in ((1, 0), (1, 777), (7, 3), (64, 100), (300, 1000), (2048, 1024)):
        part = _pre(
            residual[offset : offset + m].contiguous(), fn, hc_scale, hc_base, True
        )
        for got, ref in zip(part, full):
            assert torch.equal(got, ref[offset : offset + m]), (m, offset)
    again = _pre(residual, fn, hc_scale, hc_base, True)
    assert all(torch.equal(a, b) for a, b in zip(again, full))


@_SKIP
@pytest.mark.parametrize("hc_mult,hidden", SHAPES)
def test_matches_the_default_within_rounding(hc_mult, hidden):
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 512, seed=1)
    det = _pre(residual, fn, hc_scale, hc_base, True)
    ref = _pre(residual, fn, hc_scale, hc_base, False)
    for got, want in zip(det, ref):
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@_SKIP
@pytest.mark.parametrize("hc_mult,hidden", SHAPES)
def test_fused_norm_rows_do_not_depend_on_the_batch(hc_mult, hidden):
    # The default fused-norm launch changes its configuration at 4 * CUs
    # tokens; the deterministic one must give the same bits on both sides.
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 2304, seed=3)
    norm = _norm_weight(hidden)
    full = _pre(residual, fn, hc_scale, hc_base, True, norm)
    for m, offset in ((1, 0), (1, 1500), (7, 3), (300, 1000), (1024, 0), (1280, 1024)):
        part = _pre(
            residual[offset : offset + m].contiguous(),
            fn,
            hc_scale,
            hc_base,
            True,
            norm,
        )
        for got, ref in zip(part, full):
            assert torch.equal(got, ref[offset : offset + m]), (m, offset)
    again = _pre(residual, fn, hc_scale, hc_base, True, norm)
    assert all(torch.equal(a, b) for a, b in zip(again, full))


@_SKIP
@pytest.mark.parametrize("hc_mult,hidden", SHAPES)
def test_fused_norm_matches_the_default_within_rounding(hc_mult, hidden):
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 512, seed=4)
    norm = _norm_weight(hidden)
    det = _pre(residual, fn, hc_scale, hc_base, True, norm)
    ref = _pre(residual, fn, hc_scale, hc_base, False, norm)
    for got, want in zip(det, ref):
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@_SKIP
def test_refuses_what_it_cannot_keep_invariant():
    residual, fn, hc_scale, hc_base = _inputs(4, 4096, 8)
    with pytest.raises(NotImplementedError):
        mhc_pre(
            residual, fn, hc_scale, hc_base, deterministic=True, large_m_splitk=True
        )


def _sweep(tokens_list):
    rows = []
    for hc_mult, hidden in SHAPES:
        residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, max(tokens_list))
        for m in tokens_list:
            x = residual[:m].contiguous()
            _, us_default = run_perftest(_pre, x, fn, hc_scale, hc_base, False)
            _, us_det = run_perftest(_pre, x, fn, hc_scale, hc_base, True)
            rows.append((hc_mult, hidden, m, us_default, us_det))
    print("| hc_mult | hidden | tokens | default us | deterministic us |")
    print("|---|---|---|---|---|")
    for hc_mult, hidden, m, a, b in rows:
        print(f"| {hc_mult} | {hidden} | {m} | {a:.1f} | {b:.1f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-t", "--tokens", type=int, nargs="+", default=[1, 8, 64, 512, 4096]
    )
    args = parser.parse_args()
    raise SystemExit(pytest.main([__file__, "-q"]) or _sweep(args.tokens) or 0)
