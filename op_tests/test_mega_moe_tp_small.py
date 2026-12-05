# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTP's small-M entry (``MegaMoeTP.small_weights`` / ``small_ok`` / ``forward_small``): the decode-size
(8-128 row) MoE of E128 top-4, H6144 / I768 with MXFP4 routed experts and an MXFP8 shared expert (MiniMax-M3.1 TP4).

* ``test_forward_small_matches_chain``: bit-identical to composing the chain ops here (``route_quant_small`` with
  the table config, ``decode_expert_gemms``, ``moe_slots_shared_reduce``) on operands laid out by this file.
* ``test_matches_logical_reference``: the independent end-to-end check. Weights and scales (non-constant, routed
  and shared) go through the production shuffle helpers and the output is compared with an fp32 torch model of the
  logical tensors, so a wrong scale re-layout or weight interpretation fails it (shown by
  ``test_logical_reference_detects_a_wrong_scale_relayout``).
* operand validation (ValueError) and the ``num_valid_rows`` pad rows.
* latency (opt-in): ``AITER_SMALL_M_BENCH=1 python3 -m pytest -q -s op_tests/test_mega_moe_tp_small.py -k bench``.

Single GPU, gfx950. CI runs this file through pytest (``.github/scripts/aiter_test.sh``).
"""

import os
import time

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

from aiter import dtypes
from aiter.ops.flydsl.kernels.mega_moe_tp import decode_expert_gemms as gemms
from aiter.ops.flydsl.kernels.mega_moe_tp import decode_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_chain import route_quant_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import router_line_layout
from aiter.ops.flydsl.kernels.moe_slots_shared_reduce import moe_slots_shared_reduce
from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from op_tests import test_mega_moe_tp_small_kernels as R

H, I, E, SCALE = 6144, 768, 128, 2.0
dev = "cuda"
E8, FP8 = dtypes.fp8_e8m0, torch.float8_e4m3fn


def _u8(shape, g, lo=0, hi=256):
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.uint8, device=dev)


def _logical_layer(seed):
    """Row-major logical operands: packed MXFP4 routed weights, MXFP8 shared weights, e8m0 scales that differ per
    output row and K group (routed and shared), and the router gate / bias."""
    g = torch.Generator(device=dev).manual_seed(seed)
    f8 = lambda *shape: (torch.randn(*shape, generator=g, device=dev) * 0.15).to(FP8)
    return {
        "w1": _u8((E, 2 * I, H // 2), g),
        "w2": _u8((E, H, I // 2), g),
        "w1_scale": _u8((E, 2 * I, H // 32), g, 121, 124),
        "w2_scale": _u8((E, H, I // 32), g, 121, 124),
        "shared_w1": f8(2 * I, H),
        "shared_w2": f8(H, I),
        "shared_w1_scale": _u8((2 * I, H // 32), g, 126, 129).view(E8),
        "shared_w2_scale": _u8((H, I // 32), g, 126, 129).view(E8),
        "gate": (torch.randn(E, H, device=dev, generator=g) * 0.05).float(),
        "bias": (torch.randn(E, device=dev, generator=g) * 0.1).float(),
    }


def _routed(lg):
    """The routed experts as a model holds them: weights through ``shuffle_weight`` (16, 16), scales through
    ``shuffle_scale``. No small-M chain code."""
    return (
        shuffle_weight(lg["w1"].view(dtypes.fp4x2), (16, 16)),
        shuffle_scale(lg["w1_scale"].view(E * 2 * I, H // 32)).view(E8),
        shuffle_weight(lg["w2"].view(dtypes.fp4x2), (16, 16)),
        shuffle_scale(lg["w2_scale"].view(E * H, I // 32)).view(E8),
    )


def _small(lg, **over):
    t = dict(lg, **over)
    return MegaMoeTP.small_weights(
        t["shared_w1"],
        t["shared_w1_scale"],
        t["shared_w2"],
        t["shared_w2_scale"],
        t["gate"],
        t["bias"],
    )


def _x(n, seed=2):
    g = torch.Generator(device=dev).manual_seed(seed + n)
    return (torch.randn(n, H, device=dev, generator=g) * 0.1).bfloat16()


@pytest.fixture(scope="module")
def layer():
    lg = _logical_layer(0)
    return lg, _routed(lg), _small(lg)


def _route(x, lg):
    cfg = decode_small.small_cfg(x.shape[0])[1]
    return route_quant_small(
        x, lg["gate"], router_line_layout(lg["gate"]), lg["bias"], SCALE, cfg
    )


def _chain(x, lg, routed):
    """The chain ops composed here, on operands this function lays out (ATOM's former call sequence)."""
    n = x.shape[0]
    w1, w1_scale, w2, w2_scale = routed
    (xq, xs), (q8, s8), tw, ids = _route(x, lg)
    sw1 = shuffle_weight(lg["shared_w1"].view(FP8), layout=(16, 16))
    sw2 = shuffle_weight(lg["shared_w2"].view(FP8), layout=(16, 16))
    ss13 = decode_small._shared_s13_layout(lg["shared_w1_scale"].clone())
    ss2 = decode_small._shared_s2_layout(lg["shared_w2_scale"].clone())
    s13 = decode_small.routed_w13_scale_layout(
        w1_scale.view(torch.uint8).view(E, 2 * I, H // 32)
    )
    plan = gemms.get_plan(n, decode_small.small_cfg(n)[0].to_tiles())
    u = lambda t: t.view(torch.uint8).view(-1)
    slots, shared = gemms.decode_expert_gemms(
        plan,
        u(xq),
        u(xs),
        u(q8),
        u(s8),
        (u(w1), u(s13), u(w2), u(w2_scale)),
        (u(sw1), u(ss13), u(sw2), u(ss2)),
        ids,
        tw,
    )
    return moe_slots_shared_reduce(slots, shared, topk_ids=ids, num_experts=E)


# ---------------------------------------------------------------- the entry against the chain


@pytest.mark.parametrize("n", [8, 9, 16, 24, 32, 64, 100, 128])
def test_forward_small_matches_chain(layer, n):
    lg, routed, small = layer
    assert MegaMoeTP.small_ok(n)
    x = _x(n)
    out = MegaMoeTP.forward_small(x, *routed, small, SCALE)
    assert out.dtype == torch.bfloat16 and out.shape == (n, H)
    assert torch.equal(out, _chain(x, lg, routed))


def test_forward_small_takes_flat_scales_and_any_float_gate(layer):
    """The scales flat (as a checkpoint loader may hold them) and a gate / bias in another float dtype or the
    weights as opaque uint8: the same operands, the same bits."""
    lg, (w1, w1_scale, w2, w2_scale), small = layer
    x = _x(16)
    ref = MegaMoeTP.forward_small(x, w1, w1_scale, w2, w2_scale, small, SCALE)
    flat = MegaMoeTP.forward_small(
        x, w1, w1_scale.reshape(-1), w2, w2_scale.reshape(-1), small, SCALE
    )
    assert torch.equal(flat, ref)
    other = _small(
        lg,
        gate=lg["gate"].double(),
        bias=lg["bias"].double(),
        shared_w1=lg["shared_w1"].view(torch.uint8),
        shared_w2_scale=lg["shared_w2_scale"].view(torch.uint8).reshape(-1),
    )
    assert torch.equal(
        MegaMoeTP.forward_small(x, w1, w1_scale, w2, w2_scale, other), ref
    )


@pytest.mark.parametrize("n,valid", [(8, 5), (16, 16), (40, 33), (128, 1)])
def test_num_valid_rows_masks_the_pad_rows(layer, n, valid):
    """Pad rows (stale values, a NaN and an Inf included) are not read and come back as zeros; the valid rows are
    bit for bit those of the zero-padded input. The count is read on the device (int32 or int64).
    """
    _, routed, small = layer
    x = _x(n)
    clean, dirty = x.clone(), x.clone()
    clean[valid:] = 0
    if valid < n:
        dirty[valid:] = dirty[valid:] * 50 + 7
        dirty[valid, 7], dirty[-1, 9] = float("nan"), float("inf")
    want = MegaMoeTP.forward_small(clean, *routed, small, SCALE)
    assert (want[valid:] == 0).all()
    for dtype in (torch.int32, torch.int64):
        nv = torch.tensor([valid], dtype=dtype, device=dev)
        got = MegaMoeTP.forward_small(dirty, *routed, small, SCALE, num_valid_rows=nv)
        assert torch.equal(got, want)
    with pytest.raises(ValueError):  # a host int cannot follow a CUDA-graph replay
        MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=valid)


def test_forward_small_in_a_cuda_graph_follows_num_valid_rows(layer):
    """The whole chain captured after an eager warm-up: replays follow the device-side row count and ignore
    dirty pad rows, bit for bit the eager result of the zero-padded input."""
    _, routed, small = layer
    n = 64
    x = _x(n)
    buf = x.clone()
    nv = torch.tensor([n], dtype=torch.int32, device=dev)
    MegaMoeTP.forward_small(
        buf, *routed, small, SCALE, num_valid_rows=nv
    )  # eager warm-up
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = MegaMoeTP.forward_small(buf, *routed, small, SCALE, num_valid_rows=nv)
    for valid, fill in ((n - 3, float("nan")), (1, 1e4), (n, 0.0), (17, float("inf"))):
        clean = x.clone()
        clean[valid:] = 0
        nv.fill_(valid)
        buf.copy_(x)
        buf[valid:] = fill
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            got, MegaMoeTP.forward_small(clean, *routed, small, SCALE)
        ), valid


@pytest.mark.skipif(
    os.environ.get("AITER_SMALL_M_BENCH") != "1", reason="opt-in: AITER_SMALL_M_BENCH=1"
)
def test_forward_small_bench(layer):
    """Measurement aid, no timing assertion: the wall time of a CUDA-graph replay of the whole chain per row count
    (200 replays between two synchronizes, 5 repeats)."""
    _, routed, small = layer
    for n in (8, 16, 32, 64, 128):
        x = _x(n)
        nv = torch.tensor([n], dtype=torch.int32, device=dev)
        for _ in range(3):  # eager warm-up (compiles, fills the caches)
            MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=nv)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=nv)
        us = []
        for _ in range(6):  # the first repeat is a warm-up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                graph.replay()
            torch.cuda.synchronize()
            us.append((time.perf_counter() - t0) * 1e6 / 200)
        us = sorted(us[1:])
        assert out.shape == (n, H)
        print(
            f"SMALL_M_BENCH rows={n} us_per_call={us[0]:.1f} median={us[2]:.1f}",
            flush=True,
        )


def test_small_weights_rejects_already_shuffled_shared_operands(layer):
    lg, _, _ = layer
    for name in ("shared_w1", "shared_w2"):
        tagged = shuffle_weight(lg[name].view(torch.float8_e4m3fn), layout=(16, 16))
        with pytest.raises(ValueError):
            _small(lg, **{name: tagged})


# ---------------------------------------------------------------- independent fp32 reference


def _logical_reference(lg, x, n):
    """fp32 routed (GEMM1, SwiGLU-OAI, MXFP4 requant, GEMM2, top-k weight) + shared (MXFP8) output from the logical
    tensors: each weight row scaled by its own [row, K / 32] e8m0 scale. The routes and the input codes are the
    router's (checked against torch in the kernel tests)."""
    (xq, xs), (q8, s8), wt, ids = _route(x, lg)
    x4, x8 = R._deq4(xq, xs), R._deq8(q8, s8)
    # the codes decode to the rows they quantize (FP4 / FP8 rounding)
    assert R._rel(x4, x.float()) < 0.3 and R._rel(x8, x.float()) < 0.05
    out = torch.zeros((n, H), device=dev)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = R._deq4(lg["w1"][e], lg["w1_scale"][e])  # (2I, H): gate rows, up rows
        h = R._fp4_quant_dequant(R._swiglu(x4[tok] @ w13[:I].T, x4[tok] @ w13[I:].T))
        y = h @ R._deq4(lg["w2"][e], lg["w2_scale"][e]).T
        out.index_put_((tok,), y * wt[tok, slot].unsqueeze(-1), accumulate=True)
    s13 = R._deq8(lg["shared_w1"], lg["shared_w1_scale"].view(torch.uint8))
    h8 = R._fp8_quant_dequant(R._swiglu(x8 @ s13[:I].T, x8 @ s13[I:].T))
    return (
        out + h8 @ R._deq8(lg["shared_w2"], lg["shared_w2_scale"].view(torch.uint8)).T
    )


@pytest.mark.parametrize("n", [8, 16, 64, 128])
def test_matches_logical_reference(n):
    """End to end against an independent fp32 model (no small-M layout code on the reference side)."""
    decode_small.clear_small_cache()
    lg = _logical_layer(11 + n)
    x = _x(n, 77)
    ref = _logical_reference(lg, x, n)
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    got = MegaMoeTP.forward_small(x, *_routed(lg), _small(lg), SCALE).float()
    err, err_row = R._rel(got, ref), R._rel_rows(got, ref)
    print(f"n={n}: rel err {err:.4f}, worst row {err_row:.4f}")
    R._check_close(got, ref, "e2e")  # batch norm, worst row, worst element


@pytest.mark.parametrize(
    "name", ["routed_w13_scale_layout", "_shared_s13_layout", "_shared_s2_layout"]
)
def test_logical_reference_detects_a_wrong_scale_relayout(name, monkeypatch):
    """The reference above is sensitive to each scale re-layout: with one of them replaced by a size-preserving
    wrong layout (the source bytes, not re-laid) the output leaves the tolerance by far.
    """
    n = 16
    lg = _logical_layer(11 + n)
    x = _x(n, 77)
    ref = _logical_reference(lg, x, n)
    wrong = lambda s: s.view(torch.uint8).contiguous().clone()
    monkeypatch.setattr(decode_small, name, wrong)
    decode_small.clear_small_cache()
    try:
        got = MegaMoeTP.forward_small(x, *_routed(lg), _small(lg), SCALE)
    finally:
        decode_small.clear_small_cache()  # drop the wrong layout
    err = R._rel(got, ref)
    print(f"{name} not re-laid: rel err {err:.4f}")
    assert err > 10 * R.TOL, err


def test_scale_relayout_matches_logical():
    """The routed w13 scale re-layout equals shuffling the logical scales with ``is_guinterleave``."""
    raw = _u8((E, 2 * I, H // 32), torch.Generator(device=dev).manual_seed(5), 121, 124)
    held = shuffle_scale(raw.view(E * 2 * I, H // 32)).view(E, 2 * I, H // 32)
    want = shuffle_scale(
        raw.view(E * 2 * I, H // 32), E, is_guinterleave=True, gate_up=True
    )
    assert torch.equal(
        decode_small.routed_w13_scale_layout(held), want.view(torch.uint8)
    )


# ---------------------------------------------------------------- validation


def _retag(t, **tags):
    """A new tensor object over the same storage carrying ``is_shuffled`` and ``tags``."""
    v = t.view(t.shape)
    v.is_shuffled = True
    for k, val in tags.items():
        setattr(v, k, val)
    return v


@pytest.mark.parametrize("n", [1, 7, 129])
def test_rows_outside_the_window_raise(layer, n):
    _, routed, small = layer
    assert not MegaMoeTP.small_ok(n)
    with pytest.raises(ValueError, match="rows"):
        MegaMoeTP.forward_small(_x(n), *routed, small)


@pytest.mark.parametrize(
    "pos,tags",
    [
        (0, {"aiter_shuffle_layout": (32, 16)}),
        (0, {"gate_up_interleave": True}),
        (2, {"aiter_shuffle_is_guinterleave": True}),
        (2, {"a8w4_gfx942_layout": True}),
        (1, {"gate_up_interleave": True}),
        (3, {"gate_up_interleave": True}),
        (1, {"a8w4_gfx942_layout": True}),
        (3, {"a8w4_gfx942_layout": True}),
    ],
)
def test_conflicting_layout_tags_raise(layer, pos, tags):
    """``is_shuffled`` alone does not name the layout: a tag of ``aiter.ops.shuffle`` for another shuffle tile, an
    interleaved gate / up order or a re-laid scale is refused, not read as the (16, 16) separated layout.
    """
    _, routed, small = layer
    bad = list(routed)
    bad[pos] = _retag(routed[pos], **tags)
    with pytest.raises(ValueError, match=("w1", "w1_scale", "w2", "w2_scale")[pos]):
        MegaMoeTP.forward_small(_x(16), *bad, small)
    # the tags ``shuffle_weight(w, (16, 16))`` sets (the fixture's weights carry them) are the served layout
    assert routed[0].aiter_shuffle_layout == (16, 16)


def test_wrong_operands_raise(layer):
    """An operand of the right byte count in another encoding, shape or place is refused, not reinterpreted."""
    lg, (w1, s1, w2, s2), small = layer
    x = _x(16)
    plain = w1.view(w1.shape)  # no is_shuffled marker
    as_fp8 = _retag(w2.view(torch.uint8).view(FP8))  # FP8 bytes are not packed FP4
    bad_calls = [
        (x.float(), w1, s1, w2, s2, small),
        (x[:, : H // 2], w1, s1, w2, s2, small),
        (torch.cat([x, x], 1)[:, :H], w1, s1, w2, s2, small),  # rows not contiguous
        (x, plain, s1, w2, s2, small),
        (x, w1, s1, as_fp8, s2, small),
        (x, w1, s1.view(torch.uint8).view(FP8), w2, s2, small),  # E4M3 is not E8M0
        (x, w1, s1.reshape(-1)[:-32], w2, s2, small),
        (x, w1, s1, w2, None, small),
        (x, w1, s1, _retag(w2.cpu()), s2, small),
        (x, w1, s1, w2, s2, None),
        (x, w1, s1, w2, s2, {k: v for k, v in small.items() if k != "gate"}),
        (x.cpu(), w1, s1, w2, s2, small),
    ]
    for args in bad_calls:
        with pytest.raises(ValueError):
            MegaMoeTP.forward_small(*args)
    # small_weights: None for another shape, ValueError for another encoding of the right shape
    assert _small(lg, gate=lg["gate"][:64].contiguous()) is None
    assert _small(lg, shared_w2=lg["shared_w2"][:, : I // 2].contiguous()) is None
    assert _small(lg, shared_w1=lg["shared_w1"].cpu()) is None
    with pytest.raises(ValueError):
        _small(lg, shared_w1=lg["shared_w1"].view(torch.float8_e5m2))
    with pytest.raises(ValueError):
        _small(lg, shared_w1_scale=lg["shared_w1_scale"].view(FP8))
    with pytest.raises(ValueError):
        _small(lg, bias=lg["bias"].long())
