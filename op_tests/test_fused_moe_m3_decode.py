# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3.1 TP4 decode MoE (E128 top-4, H6144 / I768, MXFP4 routed experts + MXFP8 shared expert) through the
public ``fused_moe`` interface (``shared_folded=True``, the ``flydsl_m3decode`` whole-graph row of
``tuned_shared_fmoe.csv``) and the router entry ``moe_route_quant``.

* tests: the integrated path is bit-identical to calling the chain ops directly (``route_quant_small`` +
  ``decode_expert_gemms`` + ``moe_slots_shared_reduce``) for every row count and for the tiling configs the tuner
  enumerates; the re-laid scales match a logical reference; a missing row and an out-of-contract request fail closed.
  ``test_matches_logical_reference`` is the independent end-to-end check: weights and scales (non-constant, routed
  and shared) go through the production shuffle helpers and the output is compared with an fp32 torch model of the
  logical tensors, so a wrong scale re-layout or weight interpretation fails it.
* ``python op_tests/test_fused_moe_m3_decode.py``: the layer timing table (CUDA-graph replay median, cold weights,
  ABAB) of the public path (gate GEMM + topk_gating + 2-stage fused_moe + shared MXFP8 MLP), the integrated path with
  the public router, with the fused router entry, and the chain ops called directly.
"""

import argparse
import statistics

import pytest
import torch

pytest.importorskip("flydsl")
from aiter.jit.utils.chip_info import get_gfx_runtime

# a module-wide mark (not a module-level skip) keeps the tests collected on other GPUs, so the per-file pytest
# run reports skips instead of "no tests collected" (exit code 5)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, moe_route_quant
from aiter.ops.flydsl import fused_moe_m3_decode as m3
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_bench import (
    DEV as dev,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_bench import (
    ROWS,
    SCALE,
    E,
    H,
    I,
    _u8,
    chain_direct,
    graph_median_us,
    integrated,
    integrated_public_router,
    integrated_router,
    make_layer,
    make_router,
    make_x,
    public_path,
    shared_kw,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_cfg import (
    expert_candidates,
    router_candidates,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_chain import route_quant_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import router_line_layout
from op_tests import test_mega_moe_tp_decode_expert_gemms as R

# ---------------------------------------------------------------- tests


def _tuned_router_cfg(n):
    from aiter.fused_moe import _decode_route_cfg_names, get_padded_M
    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_moe_cfg import RouterCfg

    names = _decode_route_cfg_names(AITER_CONFIGS.AITER_CONFIG_SHARED_FMOE_FILE)
    name = names.get(("gfx950", get_cu_num(), get_padded_M(n), H, I, E, 4))
    cfg = None if name is None else RouterCfg.parse(name)
    return cfg if cfg is not None and cfg.fits(n) else None


@pytest.mark.parametrize("n", ROWS + (9, 24, 100))
def test_integrated_matches_chain(n):
    L, (gate, bias), x = make_layer(), make_router(), make_x(n)
    lines = router_line_layout(gate)
    ref, w, ids = chain_direct(x, L, gate, lines, bias)
    # the router entry runs the tuned row's router config (another split-K sums in another order: compare with
    # the chain ops on that same config)
    ref_r, _, _ = chain_direct(x, L, gate, lines, bias, rcfg=_tuned_router_cfg(n))
    # bf16 rows: the row-quant runs inside the whole-graph implementation
    assert torch.equal(integrated(x, L, w, ids), ref)
    # the router entry in front: bit-identical routes and output
    assert torch.equal(integrated_router(x, L, gate, bias), ref_r)


@pytest.mark.parametrize("n", ROWS)
def test_expert_configs_are_bit_identical(n):
    """Every tiling the tuner may pick keeps the K order: same bits as the default tiling."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(n)
    lines = router_line_layout(gate)
    ref, _, _ = chain_direct(x, L, gate, lines, bias)
    bad, checked = [], 0
    for cfg in expert_candidates(n):
        # every candidate is a legal tiling: an exception is a failure, not a skipped iteration
        out, _, _ = chain_direct(x, L, gate, lines, bias, ecfg=cfg)
        if not torch.equal(out, ref):
            bad.append(cfg.name())
        checked += 1
    assert checked == len(expert_candidates(n)) and not bad, bad


@pytest.mark.parametrize("n", ROWS)
def test_router_configs_pick_the_same_routes(n):
    """Every router config the tuner may pick routes like the default: same experts; weights within fp32
    rounding of a different split-K sum order."""
    (gate, bias), x = make_router(), make_x(n)
    lines = router_line_layout(gate)
    _, _, w0, ids0 = route_quant_small(x, gate, lines, bias, SCALE)
    for cfg in router_candidates(n):
        print(f"router n={n} {cfg.name()}", flush=True)
        r = route_quant_small(x, gate, lines, bias, SCALE, cfg)
        torch.cuda.synchronize()
        if r is None:
            continue
        (_xq, _), (_q8, _), w, ids = r
        assert torch.equal(ids.sort(-1).values, ids0.sort(-1).values), cfg.name()
        torch.testing.assert_close(
            w.sort(-1).values, w0.sort(-1).values, rtol=1e-4, atol=1e-5
        )


def test_scale_relayout_matches_logical():
    """The routed w13 scale re-layout equals shuffling the logical scales with ``is_guinterleave``."""
    from aiter.ops.shuffle import shuffle_scale

    g = torch.Generator(device=dev).manual_seed(5)
    raw = _u8((E, 2 * I, H // 32), g, 121, 124)
    atom_layout = shuffle_scale(raw.view(E * 2 * I, H // 32)).view(E, 2 * I, H // 32)
    want = shuffle_scale(
        raw.view(E * 2 * I, H // 32), E, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)
    assert torch.equal(m3.routed_w13_scale_layout(atom_layout), want)


# ---- independent end-to-end reference: logical tensors -> production shuffle helpers -> fused_moe


def _logical_layer(seed):
    """Row-major logical operands: packed MXFP4 routed weights, MXFP8 shared weights, and e8m0 scales that differ
    per output row and K group (routed and shared)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    f8 = lambda *shape: (torch.randn(*shape, generator=g, device=dev) * 0.15).to(
        torch.float8_e4m3fn
    )
    return {
        "w1": _u8((E, 2 * I, H // 2), g),
        "w2": _u8((E, H, I // 2), g),
        "w1_scale": _u8((E, 2 * I, H // 32), g, 121, 124),
        "w2_scale": _u8((E, H, I // 32), g, 121, 124),
        "shared_w1": f8(2 * I, H),
        "shared_w2": f8(H, I),
        "shared_w1_scale": _u8((2 * I, H // 32), g, 126, 129),
        "shared_w2_scale": _u8((H, I // 32), g, 126, 129),
    }


def _production_layer(lg):
    """The logical layer as a model holds it: weights through ``shuffle_weight`` (16, 16), routed scales through
    ``shuffle_scale``, shared scales row-major. No decode-chain code."""
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    e8 = dtypes.fp8_e8m0
    return {
        "w1": shuffle_weight(lg["w1"].view(dtypes.fp4x2), (16, 16)),
        "w2": shuffle_weight(lg["w2"].view(dtypes.fp4x2), (16, 16)),
        "w1_scale": shuffle_scale(lg["w1_scale"].view(E * 2 * I, H // 32)).view(e8),
        "w2_scale": shuffle_scale(lg["w2_scale"].view(E * H, I // 32)).view(e8),
        "shared_w1": shuffle_weight(lg["shared_w1"].view(1, 2 * I, H), (16, 16)),
        "shared_w2": shuffle_weight(lg["shared_w2"].view(1, H, I), (16, 16)),
        "shared_w1_scale": lg["shared_w1_scale"].view(e8),
        "shared_w2_scale": lg["shared_w2_scale"].view(e8),
    }


def _logical_inputs(n):
    """bf16 rows, their MXFP4 / MXFP8 codes (the router-side quant) and the fp32 values those codes hold."""
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_topk_quant import (
        quant_mxfp4_mxfp8,
    )

    g = torch.Generator(device=dev).manual_seed(77 + n)
    x = (torch.randn(n, H, generator=g, device=dev) * 0.1).bfloat16()
    (xq, xs), (q8, s8) = quant_mxfp4_mxfp8(x)
    x4 = R._fp4_to_f32(xq) * R._e8m0(xs).repeat_interleave(32, dim=-1)
    x8 = q8.view(torch.float8_e4m3fn).float() * R._e8m0(s8).repeat_interleave(
        32, dim=-1
    )
    # the codes decode to the rows they quantize (FP4 / FP8 rounding)
    assert R._rel(x4, x.float()) < 0.3 and R._rel(x8, x.float()) < 0.05
    ids = torch.stack(
        [torch.randperm(E, generator=g, device=dev)[:4] for _ in range(n)]
    ).to(torch.int32)
    wt = torch.rand((n, 4), generator=g, device=dev)
    return x, (xq, xs, q8, s8), (x4, x8), ids, wt


def _logical_reference(lg, x4, x8, ids, wt):
    """fp32 routed (GEMM1, SwiGLU-OAI, MXFP4 requant, GEMM2, top-k weight) + shared (MXFP8) output from the
    logical tensors: each weight row scaled by its own [row, K / 32] e8m0 scale."""
    deq4 = lambda w, s: R._fp4_to_f32(w) * R._e8m0(s).repeat_interleave(32, dim=-1)
    deq8 = lambda w, s: w.float() * R._e8m0(s).repeat_interleave(32, dim=-1)
    out = torch.zeros((x4.shape[0], H), device=x4.device)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = deq4(lg["w1"][e], lg["w1_scale"][e])  # (2I, H): gate rows, up rows
        h = R._fp4_quant_dequant(R._swiglu(x4[tok] @ w13[:I].T, x4[tok] @ w13[I:].T))
        y = h @ deq4(lg["w2"][e], lg["w2_scale"][e]).T
        out.index_put_((tok,), y * wt[tok, slot].unsqueeze(-1), accumulate=True)
    s13 = deq8(lg["shared_w1"], lg["shared_w1_scale"])
    h8 = R._fp8_quant_dequant(R._swiglu(x8 @ s13[:I].T, x8 @ s13[I:].T))
    return out + h8 @ deq8(lg["shared_w2"], lg["shared_w2_scale"]).T


def _prequantized(L, codes, ids, wt):
    from aiter import dtypes

    xq, xs, q8, s8 = codes
    return _fmoe16(
        L, wt, ids, xq.view(dtypes.fp4x2), a1_scale=xs, shared_a1=(q8, s8)
    ).float()


@pytest.mark.parametrize("n", [8, 16, 64, 128])
def test_matches_logical_reference(n):
    """End to end against an independent fp32 model (no decode-chain layout code on the reference side)."""
    m3.clear_derived_weight_cache()
    lg = _logical_layer(11 + n)
    L = _production_layer(lg)
    x, codes, (x4, x8), ids, wt = _logical_inputs(n)
    ref = _logical_reference(lg, x4, x8, ids, wt)
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    got = _prequantized(L, codes, ids, wt)
    err, err_row = R._rel(got, ref), R._rel_rows(got, ref)
    print(f"n={n}: rel err {err:.4f}, worst row {err_row:.4f}")
    assert err < R.TOL and err_row < R.TOL_ROW, (err, err_row)
    # bf16 rows: the same quant runs inside the implementation
    assert torch.equal(_fmoe16(L, wt, ids, x).float(), got)


@pytest.mark.parametrize("which", ["s13", "ss13", "ss2"])
def test_logical_reference_detects_a_wrong_scale_relayout(which, monkeypatch):
    """The reference above is sensitive to each scale re-layout: with one of them replaced by a size-preserving
    wrong layout (the source bytes, not re-laid) the output leaves the tolerance by far.
    """
    n = 16
    lg = _logical_layer(11 + n)
    L = _production_layer(lg)
    _, codes, (x4, x8), ids, wt = _logical_inputs(n)
    ref = _logical_reference(lg, x4, x8, ids, wt)
    name = {
        "s13": "routed_w13_scale_layout",
        "ss13": "_shared_s13_layout",
        "ss2": "_shared_s2_layout",
    }[which]
    monkeypatch.setattr(m3, name, lambda s: s.view(torch.uint8).contiguous().clone())
    m3.clear_derived_weight_cache()
    try:
        err = R._rel(_prequantized(L, codes, ids, wt), ref)
    finally:
        m3.clear_derived_weight_cache()  # drop the wrong layout
    print(f"{which} not re-laid: rel err {err:.4f}")
    assert err > 10 * R.TOL, err


def _retag(t, **tags):
    """A new tensor object over the same storage carrying ``is_shuffled`` and ``tags``."""
    v = t.view(t.shape)
    v.is_shuffled = True
    for k, val in tags.items():
        setattr(v, k, val)
    return v


@pytest.mark.parametrize(
    "key,tags",
    [
        ("w1", {"aiter_shuffle_layout": (32, 16)}),
        ("w1", {"gate_up_interleave": True}),
        ("w2", {"aiter_shuffle_is_guinterleave": True}),
        ("w2", {"a8w4_gfx942_layout": True}),
        ("shared_w1", {"aiter_shuffle_layout": (16, 32)}),
        ("shared_w1", {"aiter_shuffle_is_guinterleave": True}),
        ("shared_w2", {"aiter_shuffle_layout": (32, 32)}),
        ("w1_scale", {"gate_up_interleave": True}),
        ("shared_w1_scale", {"gate_up_interleave": True}),
        ("shared_w2_scale", {"gate_up_interleave": False}),
    ],
)
def test_conflicting_layout_tags_fail_closed(key, tags):
    """``is_shuffled`` alone does not name the layout: a tag of ``aiter.ops.shuffle`` for another shuffle tile, an
    interleaved gate / up order or a re-laid scale is refused, not read as the (16, 16) separated layout.
    """
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    with pytest.raises(NotImplementedError, match=key):
        _fmoe16(dict(L, **{key: _retag(L[key], **tags)}), w, ids, x)


def test_matching_layout_tags_are_accepted():
    """The tags ``shuffle_weight(w, (16, 16))`` sets (and an explicit separated gate / up tag) are the served layout."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    ok = {"aiter_shuffle_layout": (16, 16), "aiter_shuffle_is_guinterleave": False}
    tagged = dict(L)
    for k in ("w1", "w2", "shared_w1", "shared_w2"):
        tagged[k] = _retag(L[k], gate_up_interleave=False, **ok)
    assert torch.equal(_fmoe16(tagged, w, ids, x), _fmoe16(L, w, ids, x))


@pytest.mark.parametrize("n", [1, 4, 7, 129])
def test_route_quant_serves_only_the_folded_rows(n):
    """The router entry returns None for a row count ``fused_moe(shared_folded=True)`` refuses (the internal router
    covers 1-128 rows), so a caller selecting the chain on a non-None result keeps its fallback.
    """
    gate, bias = make_router()
    assert moe_route_quant(make_x(n), gate, bias) is None


@pytest.mark.parametrize("n", [8, 128])
def test_route_quant_result_is_accepted_by_fused_moe(n):
    L, (gate, bias) = make_layer(), make_router()
    assert integrated_router(make_x(n), L, gate, bias).shape == (n, H)


def test_fails_closed():
    L, (gate, bias), x = make_layer(), make_router(), make_x(4)
    _, _, w, ids = route_quant_small(x, gate, router_line_layout(gate), bias, SCALE)
    with pytest.raises(NotImplementedError):  # 4 rows: no row, no fallback
        integrated(x, L, w, ids)
    x = make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    with pytest.raises(NotImplementedError):  # a bias is outside the kernels' contract
        fused_moe(
            x,
            L["w1"],
            L["w2"],
            w,
            ids,
            activation=ActivationType.Swiglu,
            quant_type=QuantType.per_1x32,
            w1_scale=L["w1_scale"],
            w2_scale=L["w2_scale"],
            bias1=torch.zeros(E, 2 * I, device=dev),
            **shared_kw(L),
        )


@pytest.mark.parametrize(
    "kw",
    [
        {"a2_scale": torch.ones(1)},
        {"w1_global_scale": torch.ones(1)},
        {"w2_global_scale": torch.ones(1)},
        {"linear_beta": 1.0},
        {"splitk": 2},
    ],
)
def test_ignored_arguments_fail_closed(kw):
    """An argument the decode chain does not implement is refused, not silently dropped."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    with pytest.raises(NotImplementedError):
        fused_moe(
            x,
            L["w1"],
            L["w2"],
            w,
            ids,
            activation=ActivationType.Swiglu,
            quant_type=QuantType.per_1x32,
            w1_scale=L["w1_scale"],
            w2_scale=L["w2_scale"],
            **kw,
            **shared_kw(L),
        )


def _fmoe16(L, w, ids, x, **kw):
    return fused_moe(
        x,
        L["w1"],
        L["w2"],
        w,
        ids,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        w1_scale=L["w1_scale"],
        w2_scale=L["w2_scale"],
        **{**shared_kw(L), **kw},
    )


def test_activation_overrides_fail_closed():
    """The row quantizes to the weights' dtype: another activation dtype / quant type is refused, the weights'
    own dtype is the same request as no override."""
    from aiter import dtypes

    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    for kw in (
        {"quant_dtype_a": dtypes.fp8},
        {"quant_dtype_a2": dtypes.fp4x2},
        {"quant_type_a": QuantType.per_Token.value},
    ):
        with pytest.raises(NotImplementedError):
            _fmoe16(L, w, ids, x, **kw)
    assert torch.equal(
        _fmoe16(L, w, ids, x, quant_dtype_a=L["w1"].dtype), _fmoe16(L, w, ids, x)
    )


def test_shared_weights_must_be_preshuffled_e4m3():
    """The kernels hard-code the preshuffled E4M3FN operand layout: a row-major or E5M2 shared weight of the right
    size is refused, not reinterpreted."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    plain = dict(L, shared_w1=L["shared_w1"].clone())  # no is_shuffled marker
    plain["shared_w1"].is_shuffled = False
    e5m2 = dict(L, shared_w2=L["shared_w2"].view(torch.uint8).view(torch.float8_e5m2))
    e5m2["shared_w2"].is_shuffled = True
    for bad in (plain, e5m2):
        with pytest.raises(NotImplementedError):
            _fmoe16(bad, w, ids, x)


def test_prequantized_codes_keep_their_encoding():
    """moe_route_quant's opaque uint8 codes are accepted; typed codes of another encoding (E5M2 shared codes,
    FP8 routed codes) with the right element count are refused, not reinterpreted."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    (q4, s4), (q8, s8), w, ids = moe_route_quant(x, gate, bias)
    ok = _fmoe16(L, w, ids, q4, a1_scale=s4, shared_a1=(q8, s8))
    assert ok.shape == (16, H)
    with pytest.raises(NotImplementedError):
        _fmoe16(L, w, ids, q4, a1_scale=s4, shared_a1=(q8.view(torch.float8_e5m2), s8))
    with pytest.raises(NotImplementedError):
        _fmoe16(
            L, w, ids, q4.view(torch.float8_e4m3fn), a1_scale=s4, shared_a1=(q8, s8)
        )


def test_shared_folded_rejects_unsupported_clamp_and_bad_output():
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    with pytest.raises(
        NotImplementedError
    ):  # the shared GEMM hard-codes the limit-7 clamp
        _fmoe16(L, w, ids, x, clamp_shared=False)
    ok = torch.empty(16, H, dtype=torch.bfloat16, device=dev)
    assert _fmoe16(L, w, ids, x, output=ok) is ok
    for bad in (
        torch.empty(16, H, dtype=torch.float32, device=dev),
        torch.empty(H, 16, dtype=torch.bfloat16, device=dev).t(),
        torch.empty(8, H, dtype=torch.bfloat16, device=dev),
    ):
        with pytest.raises(RuntimeError):
            _fmoe16(L, w, ids, x, output=bad)
    with pytest.raises(RuntimeError):  # overlaps hidden_states
        _fmoe16(L, w, ids, x, output=x)


def test_routed_weight_and_scale_dtypes_are_validated():
    """A weight / scale of the right byte count but another encoding (FP8 weights read as packed FP4, E4M3 scales
    read as E8M0 exponents) is refused, not reinterpreted."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(16)
    _, w, ids = chain_direct(x, L, gate, router_line_layout(gate), bias)
    w2 = L["w2"].view(torch.uint8).view(torch.float8_e4m3fn)
    w2.is_shuffled = True
    with pytest.raises(NotImplementedError):
        _fmoe16(dict(L, w2=w2), w, ids, x)
    bad = L["w1_scale"].view(torch.uint8).view(torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError):
        _fmoe16(dict(L, w1_scale=bad), w, ids, x)


def test_derived_cache_key_includes_strides():
    """Two views of one storage with the same pointer / shape but different strides hold different logical
    values: they must not share a cache entry."""
    m3.clear_derived_weight_cache()
    base = torch.arange(64 * 224, device=dev, dtype=torch.int32).to(torch.uint8)
    a = base.as_strided((64, 192), (224, 1))
    b = base.as_strided((64, 192), (192, 1))
    ra = m3._derived("t", a, lambda t: t.contiguous().clone())
    rb = m3._derived("t", b, lambda t: t.contiguous().clone())
    assert torch.equal(ra, a) and torch.equal(rb, b) and not torch.equal(ra, rb)


def test_derived_cache_keeps_its_source_alive():
    """The cached layout holds its source tensor, so a freed layer's address cannot alias another layer's entry."""
    m3.clear_derived_weight_cache()
    L = make_layer()
    m3.prepare_decode_weights(L["w1_scale"], L["shared_w1_scale"], L["shared_w2_scale"])
    assert all(src is not None for _, src in m3._DERIVED.values())


def test_shared_scale_layouts_are_cached_independently():
    """Replacing only the down scales re-lays only ``ss2``; the gate / up layout stays the cached one."""
    L = make_layer()
    _, ss13, ss2 = m3.prepare_decode_weights(
        L["w1_scale"], L["shared_w1_scale"], L["shared_w2_scale"]
    )
    new_down = L["shared_w2_scale"].view(torch.uint8).clone()
    new_down[0, 0] ^= 1
    _, ss13b, ss2b = m3.prepare_decode_weights(
        L["w1_scale"], L["shared_w1_scale"], new_down
    )
    assert ss13b is ss13
    assert not torch.equal(ss2b, ss2)
    want = m3.shared_scale_layouts(L["shared_w1_scale"], new_down)[1]
    assert torch.equal(ss2b, want)


@pytest.mark.parametrize("case", ["all_dropped", "mixed"])
def test_dropped_routes_contribute_nothing(case):
    """An id outside [0, E) is a dropped route: its slot adds zero (the same output as that slot's weight being 0),
    not uninitialized GEMM2 buffer contents."""
    n = 16
    L, x = make_layer(), make_x(n)
    ids = torch.randint(0, E, (n, 4), dtype=torch.int32, device=dev)
    w = torch.rand((n, 4), device=dev)
    dropped = ids.clone()
    zeroed = w.clone()
    if case == "all_dropped":
        dropped.fill_(-1)
        zeroed.zero_()
    else:
        dropped[:, 1] = -1
        dropped[2, :] = E
        zeroed[:, 1] = 0
        zeroed[2, :] = 0
    # poison the allocator so an uninitialized slot buffer would read NaN
    junk = torch.full((n, 4, H), float("nan"), dtype=torch.bfloat16, device=dev)
    del junk
    got = integrated(x, L, w, dropped)
    want = integrated(x, L, zeroed, ids)
    assert torch.isfinite(got.float()).all()
    assert torch.equal(got, want)


def _fmoe_routed(L, routed):
    """fused_moe on a ``moe_route_quant`` result (as ``integrated_router``)."""
    (xq, xs), (q8, s8), w, ids = routed
    return fused_moe(
        xq.view(dtypes.fp4x2),
        L["w1"],
        L["w2"],
        w,
        ids,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        w1_scale=L["w1_scale"],
        w2_scale=L["w2_scale"],
        a1_scale=xs,
        swiglu_limit=7.0,
        shared_a1=(q8, s8),
        **shared_kw(L),
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [8, 64, 128])
def test_route_quant_pad_rows_route_as_zero_rows(n, dtype):
    """``moe_route_quant(num_valid_rows=)`` at 8-128 rows (the tuned row's router config): the rows from the count
    on, whatever they hold, give exactly the codes, scales and routes of zeroed rows, and the same MoE output; the
    launches read the count on the device (no torch zero-fill)."""
    L, (gate, bias), x = make_layer(), make_router(), make_x(n)
    nv = torch.zeros(1, dtype=dtype, device=dev)
    assert torch.equal(
        integrated_router(x, L, gate, bias),
        _fmoe_routed(L, moe_route_quant(x, gate, bias, SCALE, num_valid_rows=None)),
    )
    for valid in (1, n - 3, n):
        nv.fill_(valid)
        stale, zeroed = x.clone(), x.clone()
        stale[valid:] = stale[valid:] * 50 + 7
        if valid < n:
            stale[valid, 7] = float("nan")
            stale[-1, 9] = float("inf")
        zeroed[valid:] = 0
        got = moe_route_quant(stale, gate, bias, SCALE, num_valid_rows=nv)
        want = moe_route_quant(zeroed, gate, bias, SCALE)
        for g, w in zip(got[:2], want[:2]):
            assert torch.equal(g[0], w[0]) and torch.equal(g[1], w[1]), valid
        assert torch.equal(got[2], want[2]) and torch.equal(got[3], want[3]), valid
        assert torch.equal(_fmoe_routed(L, got), _fmoe_routed(L, want)), valid
    # a count the launches cannot read: None, the caller's fallback
    assert moe_route_quant(x, gate, bias, SCALE, num_valid_rows=nv.cpu()) is None


def test_route_quant_rejects_other_gates_without_building_layouts():
    gate, bias = make_router()
    x = make_x(16)
    n0 = len(m3._DERIVED)
    assert moe_route_quant(x, gate.half(), bias) is None  # fp16 gate
    assert moe_route_quant(x, gate[:64].contiguous(), bias) is None  # wrong shape
    assert len(m3._DERIVED) == n0


def test_tuner_row_selection_follows_the_environment():
    """``_TempRow`` really switches the shared table (``get_config_file`` is lru-cached on the env *name*) and
    restores the previous one."""
    import aiter.fused_moe as fm
    from aiter.jit.core import AITER_CONFIGS
    from csrc.ck_gemm_moe_2stages_codegen.decode_chain_tune import (
        _TempRow,
        row_key,
    )

    before = AITER_CONFIGS.AITER_CONFIG_SHARED_FMOE_FILE  # primes the cache
    row = _TempRow(row_key(16, "gfx950", 256), "k1", "k2")
    with row:
        assert AITER_CONFIGS.AITER_CONFIG_SHARED_FMOE_FILE == row.path
    assert AITER_CONFIGS.AITER_CONFIG_SHARED_FMOE_FILE == before
    assert fm.cfg_2stages_by_file == {} or row.path not in fm.cfg_2stages_by_file


# ---------------------------------------------------------------- timing


def run_timing(rows, nsets, abab, ecfgs=None):
    gate, bias = make_router()
    gate_bf16 = gate.bfloat16()
    lines = router_line_layout(gate)
    layers = [make_layer(100 + i) for i in range(nsets)]
    print("| rows | path | us/layer (median of ABAB rounds) |")
    print("|---|---|---|")
    for n in rows:
        x = make_x(n)

        def pub(L, x=x):
            public_path(x, L, gate_bf16, bias)

        def intp(L, x=x):
            integrated_public_router(x, L, gate_bf16, bias)

        def intr(L, x=x):
            integrated_router(x, L, gate, bias)

        def chain(L, x=x):
            chain_direct(x, L, gate, lines, bias)

        paths = {
            "public": pub,
            "integrated (public router)": intp,
            "integrated (router entry)": intr,
            "chain ops direct": chain,
        }
        res = {k: [] for k in paths}
        for _ in range(abab):
            for k, f in paths.items():
                res[k].append(graph_median_us(f, layers))
        for k, v in res.items():
            print(
                f"| {n} | {k} | {statistics.median(v):.2f} ({', '.join(f'{t:.2f}' for t in v)}) |"
            )


def main():
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx950":
        print("test_fused_moe_m3_decode: needs a gfx950 GPU, skipping")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=list(ROWS))
    p.add_argument(
        "--sets", type=int, default=8, help="rotated weight sets (cold weights)"
    )
    p.add_argument("--abab", type=int, default=2)
    a = p.parse_args()
    run_timing(a.rows, a.sets, a.abab)


if __name__ == "__main__":
    main()
