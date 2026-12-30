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

SUPPORTED_GFX = ["gfx950"]
_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() not in SUPPORTED_GFX,
    reason="mhc_pre(deterministic=True) needs gfx950",
)

# (hc_mult, hidden): four-stream mHC at the hidden sizes the kernels are tuned for.
SHAPES = [(4, 4096), (4, 5120), (4, 7168)]
# The fused RMSNorm also has one-row configurations at smaller hidden sizes.
NORM_SHAPES = SHAPES + [(4, 2560), (4, 1280)]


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


def _reference(residual, fn, hc_scale, hc_base, norm_weight=None, eps=1e-6):
    """PyTorch mhc_pre at the op's defaults (as mhc_pre_ref in test_mhc.py)."""
    hc = residual.shape[-2]
    x = residual.flatten(-2, -1).float()
    mixes = (x @ fn.T) * (x.square().sum(-1, keepdim=True) / fn.shape[-1] + eps).rsqrt()
    scale = torch.cat(
        [hc_scale[0].expand(hc), hc_scale[1].expand(hc), hc_scale[2].expand(hc * hc)]
    )
    mixes = mixes * scale + hc_base
    pre_mix = mixes[:, :hc].sigmoid().unsqueeze(-1) + eps
    post_mix = mixes[:, hc : 2 * hc].sigmoid().unsqueeze(-1)
    comb = mixes[:, 2 * hc :].view(-1, hc, hc).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    layer_input = (residual * pre_mix).sum(-2)
    if norm_weight is not None:
        rms = (layer_input.float().square().mean(-1, keepdim=True) + eps).rsqrt()
        layer_input = layer_input.float() * rms * norm_weight.float()
    return post_mix, comb, layer_input.bfloat16()


def _assert_near(outs, refs):
    for got, want in zip(outs, refs):
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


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
def test_matches_the_reference(hc_mult, hidden):
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 512, seed=1)
    ref = _reference(residual, fn, hc_scale, hc_base)
    _assert_near(_pre(residual, fn, hc_scale, hc_base, True), ref)
    _assert_near(_pre(residual, fn, hc_scale, hc_base, False), ref)


@_SKIP
@pytest.mark.parametrize("hc_mult,hidden", NORM_SHAPES)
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
@pytest.mark.parametrize("hc_mult,hidden", NORM_SHAPES)
def test_fused_norm_matches_the_reference(hc_mult, hidden):
    residual, fn, hc_scale, hc_base = _inputs(hc_mult, hidden, 512, seed=4)
    norm = _norm_weight(hidden)
    ref = _reference(residual, fn, hc_scale, hc_base, norm)
    _assert_near(_pre(residual, fn, hc_scale, hc_base, True, norm), ref)
    _assert_near(_pre(residual, fn, hc_scale, hc_base, False, norm), ref)


@_SKIP
def test_refuses_what_it_cannot_keep_invariant():
    residual, fn, hc_scale, hc_base = _inputs(4, 4096, 8)
    for kwargs in (
        {"large_m_splitk": True},
        {"w_preshuffle_bf16": 1},
        {"res_preshuffle": True},
    ):
        with pytest.raises(NotImplementedError):
            mhc_pre(residual, fn, hc_scale, hc_base, deterministic=True, **kwargs)
    with pytest.raises(NotImplementedError):
        mhc_pre(residual.half(), fn, hc_scale, hc_base, deterministic=True)
    # A call whose split-K partials would pass the kernels' 32-bit byte size; the
    # expanded view allocates nothing, the refusal comes before any launch.
    big = residual[:1].expand(524288, -1, -1)
    with pytest.raises(NotImplementedError):
        mhc_pre(big, fn, hc_scale, hc_base, deterministic=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() in SUPPORTED_GFX,
    reason="checks the refusal on GPUs other than gfx950",
)
def test_refuses_other_gpus():
    residual, fn, hc_scale, hc_base = _inputs(4, 4096, 8)
    with pytest.raises(NotImplementedError):
        mhc_pre(residual, fn, hc_scale, hc_base, deterministic=True)


def _inputs_on_gpu(hc_mult, hidden, tokens, seed=5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    nmix = 2 * hc_mult + hc_mult * hc_mult
    residual = torch.randn(
        tokens, hc_mult, hidden, generator=g, device="cuda", dtype=torch.bfloat16
    )
    fn = torch.randn(nmix, hc_mult * hidden, generator=g, device="cuda") * 0.01
    hc_scale = torch.rand(3, generator=g, device="cuda")
    hc_base = torch.randn(nmix, generator=g, device="cuda") * 0.1
    return residual, fn, hc_scale, hc_base


@_SKIP
@pytest.mark.parametrize(
    "tokens,with_norm",
    # Token counts where an unrolled reducer lane past the last split would reach a
    # byte offset of 2**32 (with the fused norm from ~159k, without from ~326k).
    [(262144, True), (327680, False)],
)
def test_large_calls_keep_the_rows_of_small_ones(tokens, with_norm):
    residual, fn, hc_scale, hc_base = _inputs_on_gpu(4, 4096, tokens)
    norm = _norm_weight(4096) if with_norm else None
    full = _pre(residual, fn, hc_scale, hc_base, True, norm)
    for offset in (0, tokens - 300):
        part = _pre(
            residual[offset : offset + 300].contiguous(),
            fn,
            hc_scale,
            hc_base,
            True,
            norm,
        )
        for got, ref in zip(part, full):
            assert torch.equal(got, ref[offset : offset + 300]), offset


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
    status = pytest.main([__file__, "-q"])
    # The sweep runs deterministic=True, which other GPUs refuse (the tests skip there).
    if status == 0 and torch.cuda.is_available() and get_gfx_runtime() in SUPPORTED_GFX:
        _sweep(args.tokens)
    raise SystemExit(status)
