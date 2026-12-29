# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the fused gate_up + SwiGLU + MXFP8 quant GEMM (gfx1250).

* ``gate_up_silu_supported(n2, k)`` is True on gfx1250 for any shape meeting
  the kernel's geometry (``n2 % 128 == 0``, ``k >= 256`` and ``k % 128 == 0``),
  with no model- or shape-specific whitelist;
* ``gate_up_silu_kernel_for(m, n2, k)`` reuses main's tuned mxscale bpreshuffle
  CSV row when compatible and falls back to the generic geometry heuristic
  otherwise (compute_wmma for compute-bound M, bmm wave-cost model for small M);
* ``swiglu_limit`` follows aiter ``silu_and_mul`` on the f32 it receives
  (0, -0.0, f32 inf = no clamp; negative or NaN rejected), and the launch
  rejects bad limits, operand dtypes, strides, shapes, devices, alignment and
  kernel names before touching a GPU;
* with no kernel name the launch picks the tile from the runtime row count,
  and the functional registered op does that inside a graph compiled once for
  every row count.

Runs on CPU; no case needs a GPU. The numerical check against GEMM +
silu_and_mul + quantize_fp8 is in op_tests/test_flydsl_batched_gemm.py
(gfx1250).
"""

import math
import warnings
from types import SimpleNamespace

import pytest
import torch

from aiter.ops import batched_gemm_op_a8w8 as bop
from aiter.ops.flydsl import batched_gemm_a8w8_gfx1250 as bmm

N2, K = 4608, 5120
INTER = N2 // 2
FP8 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu


@pytest.fixture
def on_gfx1250(monkeypatch):
    """Pretend the running GPU is gfx1250."""

    @torch.compiler.assume_constant_result
    def _yes() -> bool:
        return True

    monkeypatch.setattr(bmm, "_gate_up_silu_device_ok", _yes)
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)


@pytest.mark.parametrize(
    "n2,k",
    [(512, 256), (1024, 1024), (3072, 7168), (4608, 5120), (6144, 4096), (1152, 5120)],
)
def test_picker_supports_generic_shapes(on_gfx1250, monkeypatch, n2, k):
    # Untuned shapes still pick a valid kernel via the generic heuristic across
    # small, medium, and large M.
    monkeypatch.setattr(bmm, "_gate_up_silu_tuned_kernel", lambda m, n, kk: None)
    assert bmm.gate_up_silu_supported(n2, k)
    for m in (1, 7, 32, 64, 256, 500, 1345, 4096, 16384):
        name = bmm.gate_up_silu_kernel_for(m, n2, k)
        assert name is not None and bmm.gate_up_silu_kernel_ok(name), (m, n2, k, name)
        _, cfg = bmm._parse_gate_up_silu_kernel(name)
        assert bmm._gate_up_silu_tiles_shape(cfg, n2, k), (m, n2, k, name)
    for m in (0, -1):
        assert bmm.gate_up_silu_kernel_for(m, n2, k) is None


@pytest.mark.parametrize(
    "n2,k",
    [(0, 512), (64, 512), (4672, 5120), (512, 0), (512, 128), (512, 320)],
)
def test_picker_rejects_bad_geometry(on_gfx1250, n2, k):
    assert not bmm.gate_up_silu_supported(n2, k)
    assert bmm.gate_up_silu_kernel_for(16, n2, k) is None


def test_dedicated_csv_rows_valid():
    table, _ = bmm._load_gate_up_silu_tuned()
    assert table, "gate_up_silu_mxfp8_tuned_gemm.csv must not be empty"
    for (gfx, cu, m, n2, k, blk), row in table.items():
        assert blk == "32x32"
        name = row["kernelName"].strip()
        assert bmm.gate_up_silu_kernel_ok(name), (m, n2, k, name)
        _, cfg = bmm._parse_gate_up_silu_kernel(name)
        assert bmm._gate_up_silu_tiles_shape(cfg, n2, k), (m, n2, k, name)


def test_picker_prefers_compatible_tuned_row(on_gfx1250, monkeypatch):
    monkeypatch.setattr(bmm, "_gate_up_silu_dedicated_tuned", lambda m, n, k: None)
    tuned = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm2_cn4"
    )
    monkeypatch.setattr(
        "aiter.ops.gemm_op_a8w8.get_mxscale_bpreshuffle_config",
        lambda m, n, k, blk: {"libtype": "flydsl", "kernelName": tuned},
    )
    assert bmm.gate_up_silu_kernel_for(768, N2, K) == tuned

    # Incompatible CSV row (tile_n=32) falls back to generic heuristic.
    bad_tuned = "flydsl_bmm_mxfp8_32_wmma_t64x32x1024_mw4_nw1_nb3_sk1_cm1_cn1"
    monkeypatch.setattr(
        "aiter.ops.gemm_op_a8w8.get_mxscale_bpreshuffle_config",
        lambda m, n, k, blk: {"libtype": "flydsl", "kernelName": bad_tuned},
    )
    got = bmm.gate_up_silu_kernel_for(64, N2, K)
    assert got is not None and got != bad_tuned and bmm.gate_up_silu_kernel_ok(got)


@pytest.mark.parametrize(
    "gfx,cu_num,expect",
    [
        ("gfx1250", 256, True),
        ("gfx1250", 192, True),
        ("gfx1250-strict", 96, True),
        ("gfx950", 256, False),
        ("gfx942", 304, False),
    ],
)
def test_picker_device_gate(monkeypatch, gfx, cu_num, expect):
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(bmm, "get_cu_num", lambda: cu_num)
    monkeypatch.setattr(bmm, "_gate_up_silu_tuned_kernel", lambda m, n, k: None)
    assert bmm._gate_up_silu_device_ok() is expect
    assert bmm.gate_up_silu_supported(N2, K) is expect
    got = bmm.gate_up_silu_kernel_for(1345, N2, K)
    assert (got is not None) is expect


@pytest.mark.parametrize("error", [RuntimeError, KeyError, AssertionError, ValueError])
def test_picker_undetermined_device(monkeypatch, error):
    def _fail():
        raise error("cannot tell")

    monkeypatch.setattr(bmm, "get_gfx_runtime", _fail)
    assert not bmm.gate_up_silu_supported(N2, K)
    assert bmm.gate_up_silu_kernel_for(7, N2, K) is None


@pytest.mark.parametrize(
    "name",
    [
        "flydsl_bmm_mxfp8_32_wmma_t16x64x1024_mw1_nw4_nb3_sk1_cm1_cn1",
        "flydsl_bmm_mxfp8_32_wmma_t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1_bnt",
        "flydsl_bmm_mxfp8_32_wmma_t64x128x512_mw2_nw2_nb3_sk1_cm1_cn1",
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm2_cn4",
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm4_cn2",
    ],
)
def test_kernel_ok_accepts(name):
    assert bmm.gate_up_silu_kernel_ok(name)


@pytest.mark.parametrize(
    "name",
    [
        None,
        "",
        "not_a_kernel",
        # split-K / cluster on bmm
        "flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb4_sk2_cm1_cn1",
        "flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb4_sk1_cm2_cn1",
        # the software-pipelined K loop (_pl) does not take the fused SwiGLU epilogue
        "flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl",
        # tile_n not a multiple of 64
        "flydsl_bmm_mxfp8_32_wmma_t64x96x256_mw2_nw1_nb4_sk1_cm1_cn1",
        "flydsl_bmm_mxfp8_32_wmma_t64x32x1024_mw4_nw1_nb3_sk1_cm1_cn1",
        # The gate/up gather does not use the GEMM prefetch layout.
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x256x128_mw2_nw2_nb3_sk1_cm4_cn2_l2pf",
        # persistent compute kernel not supported with fuse_quant_out
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb2_sk1_cm4_cn2_ps2",
        # the mxfp8_128 family
        "flydsl_bmm_mxfp8_128_wmma_t64x128x256_mw2_nw2_nb4_sk1_cm1_cn1",
    ],
)
def test_kernel_ok_rejects(name):
    assert not bmm.gate_up_silu_kernel_ok(name)


@pytest.mark.parametrize(
    "limit,want",
    [
        (10.0, 10.0),
        (7, 7.0),
        (0.0, 0.0),
        (1e-3, 1e-3),
        (math.inf, 0.0),
        (1e-46, 0.0),
        (5e-324, 0.0),
        (-1e-46, 0.0),
        (1e39, 0.0),
    ],
)
def test_limit_accepts(limit, want):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert bmm.gate_up_silu_limit(limit) == want


@pytest.mark.parametrize("limit", [-1.0, -1e-6, -math.inf, math.nan])
def test_limit_rejects(limit):
    with pytest.raises(ValueError, match="swiglu_limit"):
        bmm.gate_up_silu_limit(limit)


def _bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def _e8m0(amax):
    q = torch.clamp(amax, min=1e-10) / 448.0
    mant, exp = torch.frexp(q)
    return exp - 1 + (mant > 0.5).to(exp.dtype) + 127


def _silu_and_mul_ref(g, u, limit):
    lim = torch.tensor(limit, dtype=torch.float32)
    gx = _bf16(torch.minimum(g, lim))
    uy = torch.clamp(u, -lim, lim)
    return _bf16(gx / (1 + torch.exp(-gx)) * uy)


def _epilogue_model(g, u, limit, round_gate):
    lim = torch.tensor(limit, dtype=torch.float32)
    g = torch.minimum(g, lim)
    if round_gate:
        g = _bf16(g)
    u = torch.maximum(torch.minimum(u, lim), -lim)
    return _bf16(g / (1 + torch.exp(-g)) * u)


def _saturated_rows(limit):
    top = int(torch.tensor(limit).to(torch.bfloat16).view(torch.int16)) + 1
    u = torch.arange(1, top, dtype=torch.int16).view(torch.bfloat16).float()
    g = torch.full_like(u, 64.0)
    return g, u


@pytest.mark.parametrize("limit", [7.49, 5.02, 5.14])
def test_clamped_gate_rounding_matches_silu_and_mul(limit):
    assert float(torch.tensor(limit).to(torch.bfloat16)) != limit
    g, u = _saturated_rows(limit)
    ref = _silu_and_mul_ref(g, u, limit)
    new = _epilogue_model(g, u, limit, round_gate=True)
    old = _epilogue_model(g, u, limit, round_gate=False)
    assert torch.equal(new, ref)
    assert torch.equal(_e8m0(new.abs()), _e8m0(ref.abs()))
    assert bool((_e8m0(old.abs()) != _e8m0(ref.abs())).any())


@pytest.mark.parametrize("limit", [10.0, 7.5, 0.5])
def test_bf16_limits_unaffected_by_gate_rounding(limit):
    g, u = _saturated_rows(limit)
    old = _epilogue_model(g, u, limit, round_gate=False)
    assert torch.equal(old, _epilogue_model(g, u, limit, round_gate=True))


def _args(
    m=8,
    n2=N2,
    k=K,
    out_shape=None,
    scale_shape=None,
    device="meta",
    x_dtype=FP8,
    out_dtype=FP8,
):
    return {
        "XQ": torch.empty(m, k, dtype=x_dtype, device=device),
        "WQ": torch.empty(n2, k, dtype=FP8, device=device),
        "x_scale": torch.empty(m, k // 32, dtype=torch.uint8, device=device),
        "w_scale": torch.empty(n2 // 32, k // 32, dtype=torch.uint8, device=device),
        "Out": torch.empty(out_shape or (m, n2 // 2), dtype=out_dtype, device=device),
        "y_scale_out": torch.empty(
            scale_shape or (m, n2 // 64), dtype=E8M0, device=device
        ),
    }


@pytest.fixture
def other_arch(monkeypatch):
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: "gfx950")


@pytest.mark.parametrize("limit", [-1.0, math.nan])
def test_run_rejects_limit(other_arch, limit):
    with pytest.raises(ValueError, match="swiglu_limit"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(**_args(), swiglu_limit=limit)


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"k": K + 32}, "bad shapes"),
        ({"k": 128}, "bad shapes"),
        ({"n2": N2 + 64}, "bad shapes"),
        ({"out_shape": (8, INTER + 32)}, "Out must be"),
        ({"scale_shape": (8, INTER // 32 + 1)}, "Out must be"),
        ({"x_dtype": torch.bfloat16}, "XQ/WQ must be e4m3"),
        ({"out_dtype": torch.int8}, "Out must be"),
        ({"out_dtype": torch.bfloat16}, "Out must be"),
    ],
)
def test_run_rejects_operands(other_arch, kw, match):
    with pytest.raises(RuntimeError, match=match):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(**_args(**kw), swiglu_limit=10.0)


def test_run_rejects_layouts(other_arch):
    args = _args()
    wide = torch.empty(8, 2 * K, dtype=FP8, device="meta")
    with pytest.raises(RuntimeError, match="XQ must be row-contiguous"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            **{**args, "XQ": wide[:, :K]}, swiglu_limit=10.0
        )
    wq_t = torch.empty(K, N2, dtype=FP8, device="meta").t()
    with pytest.raises(RuntimeError, match="WQ must be contiguous"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(**{**args, "WQ": wq_t}, swiglu_limit=10.0)
    with pytest.raises(RuntimeError, match="must be 2-D"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            **{**args, "XQ": args["XQ"].view(8, 1, K)}, swiglu_limit=10.0
        )


def test_run_rejects_kernel(other_arch):
    for bad in ("", "not_a_kernel"):
        with pytest.raises(ValueError, match="unsupported kernel"):
            bmm.run_gate_up_silu_mxfp8_32_gfx1250(
                **_args(), swiglu_limit=10.0, kernel_name=bad
            )
    k256 = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm4_cn2"
    )
    with pytest.raises(RuntimeError, match="does not tile"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            **_args(n2=4480), swiglu_limit=10.0, kernel_name=k256
        )


def test_run_rejects_device_and_alignment(other_arch):
    args = _args(device="cpu")
    with pytest.raises(RuntimeError, match="must be on"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            **{**args, "Out": torch.empty(8, INTER, dtype=FP8, device="meta")},
            swiglu_limit=10.0,
        )
    shifted = torch.empty(8 * INTER + 1, dtype=FP8)[1:].view(8, INTER)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            **{**args, "Out": shifted}, swiglu_limit=10.0
        )


def test_run_rejects_other_arch(other_arch):
    with pytest.raises(RuntimeError, match="requires gfx1250"):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(**_args(), swiglu_limit=10.0)


@pytest.fixture
def launches(on_gfx1250, monkeypatch):
    seen = []

    def run_compiled(exe, *args, specialization_key):
        seen.append(specialization_key)

    monkeypatch.setattr(bmm, "_gate_up_silu_tuned_kernel", lambda m, n, k: None)
    monkeypatch.setattr(bmm, "_lazy_import", lambda: None)
    monkeypatch.setattr(bmm, "_check_e8m0", lambda *a, **k: None)
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: None)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: None))
    monkeypatch.setattr(bmm, "_run_compiled", run_compiled)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    return seen


def _tile_of(spec):
    if spec[0] == "gate_up_silu_compute":
        tm, tn, tk, mw, nw, _, nb, _, cn = spec[2:11]
        return ("compute", tm, tn, tk, mw, nw, nb, cn)
    _, _, tm, tn, tk, mw, nw, nb, k_pipe, b_nt, _ = spec
    return ("bmm", tm, tn, tk, mw, nw, nb, k_pipe, b_nt)


def _tile_of_name(name):
    is_compute, c = bmm._parse_gate_up_silu_kernel(name)
    if is_compute:
        return (
            "compute",
            c["tile_m"],
            c["tile_n"],
            c["tile_k"],
            c["m_warp"],
            c["n_warp"],
            c["num_buffers"],
            c["cluster_n"],
        )
    return (
        "bmm",
        c["tile_m"],
        c["tile_n"],
        c["tile_k"],
        c["m_warp"],
        c["n_warp"],
        c["num_buffers"],
        c["k_pipe"],
        bool(c["b_nt"]),
    )


def test_run_picks_tile_from_runtime_rows(launches):
    for m in (1, 500, 1345, 4096, 5000):
        bmm.run_gate_up_silu_mxfp8_32_gfx1250(**_args(m=m), swiglu_limit=10.0)
        want = bmm.gate_up_silu_kernel_for(m, N2, K)
        assert _tile_of(launches[-1]) == _tile_of_name(want), m
    explicit = "flydsl_bmm_mxfp8_32_wmma_t16x64x1024_mw1_nw4_nb3_sk1_cm1_cn1"
    bmm.run_gate_up_silu_mxfp8_32_gfx1250(
        **_args(m=4096), swiglu_limit=10.0, kernel_name=explicit
    )
    assert _tile_of(launches[-1]) == _tile_of_name(explicit)


def test_registered_op_rejects_limit(other_arch):
    args = _args(device="cpu")
    with pytest.raises((ValueError, RuntimeError), match="swiglu_limit"):
        torch.ops.aiter.gate_up_silu_mxfp8_32(
            args["XQ"], args["WQ"], args["x_scale"], args["w_scale"], -1.0
        )


def test_traced_op_picks_per_runtime_rows(launches):
    def fwd(xq, wq, xs, ws):
        act, act_scale = bop.gate_up_silu_mxfp8_32(xq, wq, xs, ws, 10.0)
        return act.view(torch.uint8).float().sum() + act_scale.view(torch.uint8).sum()

    torch._dynamo.reset()
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    compiled = torch.compile(fwd, fullgraph=True, dynamic=True, backend=backend)
    for m in (5000, 7, 1345, 2048):
        a = _args(m=m, device="cpu")
        compiled(a["XQ"], a["WQ"], a["x_scale"], a["w_scale"])
        want = bmm.gate_up_silu_kernel_for(m, N2, K)
        assert _tile_of(launches[-1]) == _tile_of_name(want), m
    assert len(frames) == 1
    torch._dynamo.reset()
