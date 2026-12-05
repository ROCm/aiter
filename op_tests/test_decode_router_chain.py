# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode-shape (1-128 row, E128 top-4, H6144) MoE routing front end:
``mega_moe_tp.decode_router_chain.route_quant_small`` against a torch reference (ids, weights, MXFP4 / MXFP8 input quant).
"""

import pytest
import torch

from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_chain import route_quant_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import router_line_layout


def _gfx950():
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


pytestmark = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")
H, E, TOPK, SCALE, G = 6144, 128, 4, 2.0, 32
# e2m1 values by nibble
E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _weights(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(E, H, device="cuda", generator=g) * 0.05).float().contiguous()
    bias = (torch.randn(E, device="cuda", generator=g) * 0.1).float()
    return w, bias


def _e8m0_fp8_ref(amax):
    """exponent byte of ceil_pow2(amax / 448), at least 1."""
    u = (amax * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    return torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp(min=1)


def _e8m0_fp4_ref(amax):
    """Quark even scale: exponent of amax plus half an e2m1 mantissa ulp (0x200000), minus 2, at least 1."""
    return ((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1)


def _dequant_fp4(q, s):
    lut = torch.tensor(E2M1, device=q.device, dtype=torch.float32)
    lo, hi = lut[(q & 15).long()], lut[(q >> 4).long()]
    v = torch.stack([lo, hi], -1).reshape(q.shape[0], -1)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, 1)


def _dequant_fp8(q, s):
    v = q.view(torch.float8_e4m3fn).float()
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, 1)


@pytest.mark.parametrize("n", [1, 8, 16, 17, 24, 32, 33, 57, 58, 64, 65, 96, 128])
def test_route_quant_small(n):
    w, bias = _weights()
    wl = router_line_layout(w)
    x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16)
    (q4, s4), (q8, s8), wt, ids = route_quant_small(x, w, wl, bias, SCALE)

    logits = x.double() @ w.double().T
    sig = torch.sigmoid(logits)
    ref_ids = torch.topk(sig + bias.double(), TOPK, dim=1).indices
    assert torch.equal(ids.long().sort(1).values, ref_ids.sort(1).values)
    sel = sig.gather(1, ids.long())
    ref_wt = sel / sel.sum(1, keepdim=True) * SCALE
    torch.testing.assert_close(wt.double(), ref_wt, rtol=1e-4, atol=1e-6)

    assert ids.dtype == torch.int32 and ((ids >= 0) & (ids < E)).all()

    xf = x.float()
    # every row's scales equal the torch rule exactly, and every row reconstructs (a lost row would score 1.0)
    amax = xf.view(n, H // G, G).abs().amax(-1)
    assert torch.equal(s8, _e8m0_fp8_ref(amax).to(torch.uint8))
    assert torch.equal(s4, _e8m0_fp4_ref(amax).to(torch.uint8))
    rel8 = (_dequant_fp8(q8, s8) - xf).norm(dim=1) / xf.norm(dim=1)
    rel4 = (_dequant_fp4(q4, s4) - xf).norm(dim=1) / xf.norm(dim=1)
    assert rel8.max() < 0.05, rel8.max()
    assert rel4.max() < 0.25, rel4.max()


def test_unsupported_inputs_return_none():
    w, bias = _weights()
    wl = router_line_layout(w)
    x = torch.randn(4, H, device="cuda", dtype=torch.bfloat16)
    assert route_quant_small(x[:0], w, wl, bias) is None  # no rows
    assert route_quant_small(x.float(), w, wl, bias) is None  # not bf16
    assert route_quant_small(x[:1].expand(58, H), w, wl, bias) is None  # stride 0
    padded = torch.randn(4, H + 32, device="cuda", dtype=torch.bfloat16)[:, :H]
    assert route_quant_small(padded, w, wl, bias) is None  # rows not contiguous
    assert route_quant_small(x, w, wl, bias[:1]) is None  # short bias
    assert route_quant_small(x, w, wl, bias.cpu()) is None  # bias on the host
    assert route_quant_small(x, w.cpu(), wl, bias) is None
    big = torch.randn(129, H, device="cuda", dtype=torch.bfloat16)
    assert route_quant_small(big, w, wl, bias) is None  # > 128 rows


def test_topk_quant_rejects_bad_outputs():
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_topk_quant import (
        splitk_biased_topk_mxfp4_mxfp8_quant,
    )

    _w, bias = _weights()
    x = torch.randn(4, H, device="cuda", dtype=torch.bfloat16)
    parts = torch.zeros(4, 48, E, device="cuda")
    ids = torch.empty(4, TOPK, device="cuda", dtype=torch.int32)
    wt = torch.empty(4, TOPK, device="cuda")
    with pytest.raises(ValueError):  # fp16 weights are half the bytes the kernel writes
        splitk_biased_topk_mxfp4_mxfp8_quant(parts, bias, wt.half(), ids, SCALE, x)
    with pytest.raises(ValueError):  # a one-element bias, the kernel reads 128
        splitk_biased_topk_mxfp4_mxfp8_quant(parts, bias[:1], wt, ids, SCALE, x)
    with pytest.raises(ValueError):  # wrong top-k width
        splitk_biased_topk_mxfp4_mxfp8_quant(
            parts, bias, wt[:, :2], ids[:, :2], SCALE, x
        )


# ---------------------------------------------------------------- pad rows (num_valid_rows)


def _mask_cfgs(n):
    """The default config, the tuned row's and every config the tuner may pick for ``n`` rows (the direct / lines /
    nblocks GEMMs with the quant in the top-k launch, and the quant appended / prepended to the GEMM launch).
    """
    from aiter.fused_moe import _decode_route_cfg_names, get_padded_M
    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_cfg import (
        RouterCfg,
        router_candidates,
    )

    cfgs = list(router_candidates(n))
    names = _decode_route_cfg_names(AITER_CONFIGS.AITER_CONFIG_SHARED_FMOE_FILE)
    name = names.get(("gfx950", get_cu_num(), get_padded_M(n), H, 768, E, TOPK))
    if name is not None:
        tuned = RouterCfg.parse(name)
        if tuned.fits(n) and tuned not in cfgs:
            cfgs.append(tuned)
    return cfgs


def _stale(n, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed + n)
    return torch.randn(n, H, device="cuda", generator=g).bfloat16()


def _with_pad(x, valid, zero):
    """x with the rows from ``valid`` on zeroed, or holding stale non-zero values (a NaN and an Inf included)."""
    out = x.clone()
    if valid < x.shape[0]:
        if zero:
            out[valid:] = 0
        else:
            out[valid:] = out[valid:] * 50 + 7  # non-zero garbage in every pad value
            out[valid, 7] = float("nan")
            out[-1, 9] = float("inf")
    return out


def _flat(r):
    (q4, s4), (q8, s8), wt, ids = r
    return q4, s4, q8, s8, wt, ids


def _same(got, want):
    return all(torch.equal(g, w) for g, w in zip(_flat(got), _flat(want)))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [8, 64, 128])
def test_pad_rows_are_masked_in_the_launches(n, dtype):
    """``num_valid_rows``: for every router config, the rows from it on (stale values, NaN / Inf included) give
    bit for bit what the unmasked chain gives for zeroed rows; the count is read on the device, so one compiled
    kernel serves every value."""
    from aiter.ops.flydsl.kernels.mega_moe_tp import (
        decode_router_gemm_nblocks,
        decode_router_topk_quant,
        decode_router_topk_sorted,
    )

    w, bias = _weights()
    wl = router_line_layout(w)
    x = _stale(n)
    cfgs = _mask_cfgs(n)
    assert {c.quant for c in cfgs} == {0, 1, 2}
    caches = [
        m._get_kernel
        for m in (
            decode_router_gemm_nblocks,
            decode_router_topk_quant,
            decode_router_topk_sorted,
        )
    ]
    nv = torch.zeros(1, dtype=dtype, device="cuda")
    checked = 0
    for cfg in cfgs:
        compiled = None
        for valid in (1, n - 3, n):
            nv.fill_(valid)
            got = route_quant_small(
                _with_pad(x, valid, zero=False), w, wl, bias, SCALE, cfg, nv
            )
            want = route_quant_small(
                _with_pad(x, valid, zero=True), w, wl, bias, SCALE, cfg
            )
            assert got is not None and want is not None, cfg.name()
            assert _same(got, want), (cfg.name(), valid)
            if valid < n:  # the stale rows do reach the outputs of an unmasked launch
                stale = _with_pad(x, valid, zero=False)
                unmasked = route_quant_small(stale, w, wl, bias, SCALE, cfg)
                assert not _same(unmasked, want), (cfg.name(), valid)
            # the value is not part of any compile key: nothing is compiled after the first value
            sizes = [c.cache_info().currsize for c in caches]
            assert compiled is None or sizes == compiled, cfg.name()
            compiled = sizes
            checked += 1
    assert checked == 3 * len(cfgs)


@pytest.mark.parametrize("n", [8, 64, 128])
def test_pad_row_count_changes_between_graph_replays(n):
    """A captured CUDA graph replays the launches without the host code: the pad rows follow the tensor's value at
    replay time (default config and the tuned row's)."""
    w, bias = _weights()
    wl = router_line_layout(w)
    x = _stale(n)
    buf = x.clone()
    nv = torch.tensor([n], dtype=torch.int32, device="cuda")
    for cfg in _mask_cfgs(n)[:1] + _mask_cfgs(n)[-1:]:
        route_quant_small(buf, w, wl, bias, SCALE, cfg, nv)  # compile outside capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = route_quant_small(buf, w, wl, bias, SCALE, cfg, nv)
        for valid in (n - 3, 1, n, 5):
            nv.fill_(valid)
            buf.copy_(_with_pad(x, valid, zero=False))
            graph.replay()
            torch.cuda.synchronize()
            want = route_quant_small(
                _with_pad(x, valid, zero=True), w, wl, bias, SCALE, cfg
            )
            assert _same(got, want), (cfg.name(), valid)


@pytest.mark.parametrize("fill", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("n", [8, 128])
def test_pad_rows_full_of_nan_or_inf_do_not_leak(n, fill):
    """Pad rows of a bucket that is not full can hold NaN / Inf in every element (a previous step's rows): the
    launches mask their loads (a select, not a multiply, which would turn 0 * NaN into NaN), so every output --
    the valid rows' included -- is bit for bit the zeroed-rows result, and finite."""
    w, bias = _weights()
    wl = router_line_layout(w)
    x = _stale(n)
    nv = torch.zeros(1, dtype=torch.int32, device="cuda")
    for cfg in _mask_cfgs(n):
        for valid in (1, n - 3):
            nv.fill_(valid)
            dirty = x.clone()
            dirty[valid:] = fill
            got = route_quant_small(dirty, w, wl, bias, SCALE, cfg, nv)
            want = route_quant_small(
                _with_pad(x, valid, zero=True), w, wl, bias, SCALE, cfg
            )
            assert got is not None and _same(got, want), (cfg.name(), valid, fill)
            wt = _flat(got)[4]
            assert torch.isfinite(wt.float()).all(), (cfg.name(), valid, fill)


def test_num_valid_rows_none_and_bad_tensors():
    """None keeps the unmasked kernels (same outputs as before); a count the launch cannot read returns None."""
    w, bias = _weights()
    wl = router_line_layout(w)
    x = _stale(64)
    base = route_quant_small(x, w, wl, bias, SCALE)
    assert _same(route_quant_small(x, w, wl, bias, SCALE, None, None), base)
    full = torch.tensor(64, dtype=torch.int64, device="cuda")  # a 0-dim count
    assert _same(route_quant_small(x, w, wl, bias, SCALE, None, full), base)
    for bad in (
        torch.tensor([64], dtype=torch.int32),  # on the host
        torch.tensor([64, 64], dtype=torch.int32, device="cuda"),
        torch.tensor([64.0], device="cuda"),
        64,
    ):
        assert route_quant_small(x, w, wl, bias, SCALE, None, bad) is None
