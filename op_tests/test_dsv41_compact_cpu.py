# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only compact TP4 host ABI tests, with the real gfx1250 shuffles."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

OPS = Path(__file__).resolve().parents[1] / "aiter" / "ops"
TUNING = {
    "AITER_TDM_NEXT_STAGE_PREFETCH": "0",
    "AITER_TDM_B_TH": "0",
    "AITER_FLYDSL_MMA_PRIO": "0",
    "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM": "2",
    "AITER_DISABLE_GROUPED_A8W4": "0",
    "AITER_FLYDSL_USE_HERD": "0",
    "AITER_FLYDSL_DISABLE_GEMM1_ACT": "0",
    "AITER_FLYDSL_DISABLE_GEMM1_REQUANT": "0",
    "AITER_GROUPED_GEMM_AS_PROLOGUE": "0",
    "AITER_FLYDSL_PERSISTENT_WORKERS": "0",
    "AITER_FLYDSL_PERSISTENT_WORKERS1": "0",
    "AITER_FLYDSL_PERSISTENT_WORKERS2": "0",
    "AITER_FLYDSL_MXFP4_CLUSTER_M": "1",
    "AITER_FLYDSL_MXFP4_CLUSTER_N": "1",
    "AITER_GROUPED_GEMM_MXFP4_EXT": "1",
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def moe(monkeypatch):
    for key in TUNING:
        monkeypatch.delenv(key, raising=False)

    def stub(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    stub("flydsl", expr=None)
    stub("flydsl.expr")
    stub(
        "aiter",
        ActivationType=SimpleNamespace(Silu=1, Swiglu=2, Situv2=3),
        QuantType=None,
        logger=None,
        dtypes=SimpleNamespace(
            fp4x2=torch.float4_e2m1fn_x2,
            fp8_e8m0=torch.float8_e8m0fnu,
            fp16=torch.float16,
        ),
    )
    stub(
        "aiter.jit.utils.build_targets",
        base_gfx_arch=str,
        is_gfx1250_family=lambda gfx: gfx == "gfx1250",
    )
    stub(
        "aiter.jit.utils.chip_info",
        get_gfx_runtime=lambda: "gfx1250",
        get_gfx_runtime_device=lambda index: "gfx1250",
    )
    stub("aiter.ops.moe_nvfp4_common", scale_gs=None)
    stub("aiter.ops", shuffle=_load("_cpu_shuffle", OPS / "shuffle.py"))
    stub("aiter.ops.flydsl.kernels.mega_moe_gfx1250.types", Stage2ScatterContext=object)
    stub(
        "aiter.ops.flydsl.kernels.tensor_shim",
        _run_compiled=None,
        current_stream_arg=None,
        ptr_arg=None,
    )
    return _load("_cpu.grouped_moe_gfx1250", OPS / "flydsl/grouped_moe_gfx1250.py")


@pytest.mark.parametrize("key,expected", TUNING.items())
def test_tuning(moe, monkeypatch, key, expected):
    assert moe.tp4_compact_compatible()
    for value in ("", expected):
        monkeypatch.setenv(key, value)
        assert moe.tp4_compact_compatible()
    monkeypatch.setenv(key, "1" if expected == "0" else "0")
    assert not moe.tp4_compact_compatible()


def _raw(experts, device="cpu"):
    return [
        torch.full((experts, n, k), 0x88, dtype=torch.uint8, device=device)
        for n, k in ((1280, 2560), (5120, 320), (1280, 160), (5120, 20))
    ]


@pytest.mark.parametrize("typed", [False, True])
def test_shuffle(moe, typed):
    # Keep the exact per-expert ABI and exercise cross-expert strides.
    moe._TP4_EXPERTS = 2
    a, b, c, d = _raw(2)
    a[:, :576].random_()
    a[:, 640:1216].random_()
    b[:, :, :288].random_()
    c.random_()
    d.random_()
    original_d = d.clone()
    inputs = (a, b, c, d)
    if typed:
        inputs = tuple(
            t.view(torch.float4_e2m1fn_x2 if i < 2 else torch.float8_e8m0fnu)
            for i, t in enumerate(inputs)
        )
    *packed, width = moe.shuffle_tp4_compact_weights(*inputs)
    assert width == 576
    assert [t.dtype for t in packed] == [t.dtype for t in inputs]
    assert all(t.is_contiguous() for t in packed)
    assert [t.shape for t in packed] == [
        (2, 1152, 2560),
        (2, 5120, 288),
        (2, 36, 5120),
        (2, 160, 640),
    ]
    w1, w2, s1, s2 = (t.view(torch.uint8) for t in packed)
    # Invert physical tiles independently of the production shuffles.
    a_out = w1.view(2, 72, 160, 16, 16).transpose(2, 3).reshape(2, 1152, 2560)
    b_out = w2.view(2, 320, 18, 16, 16).transpose(2, 3).reshape(2, 5120, 288)
    c_out = s1.view(2, 36, 40, 32, 4).transpose(2, 3).reshape(2, 1152, 160)
    d_out = s2.view(2, 160, 5, 32, 4).transpose(2, 3).reshape(2, 5120, 20)
    for out, raw in ((a_out, a), (c_out, c)):
        assert torch.equal(out[:, ::2], raw[:, :576])
        assert torch.equal(out[:, 1::2], raw[:, 640:1216])
    assert torch.equal(b_out, b[:, :, :288])
    assert torch.equal(d, original_d)
    assert torch.equal(d_out[:, :, :18], d[:, :, :18])
    assert (d_out[:, :, 18:] == 127).all()


@pytest.mark.parametrize(
    "stage,row,col,value",
    [(0, 576, 0, 1), (0, 1279, 2559, 16), (1, 0, 288, 16), (1, 5119, 319, 1)],
)
def test_nonzero_tail(moe, stage, row, col, value):
    moe._TP4_EXPERTS = 1
    tensors = _raw(1)
    tensors[stage][0, row, col] = value
    with pytest.raises(ValueError, match="W2" if stage else "W13"):
        moe.shuffle_tp4_compact_weights(*tensors)


def test_reject_bad_layout_before_shuffle(moe):
    assert moe._TP4_EXPERTS == 384
    original = _raw(1)
    with pytest.raises(ValueError, match="raw"):
        moe.shuffle_tp4_compact_weights(*original)
    moe._TP4_EXPERTS = 1
    for i, t in enumerate(original):
        for bad in (
            None,
            t.flatten(0, 1),
            t.to(torch.int16),
            t.to(torch.bool),
            t.transpose(1, 2).contiguous().transpose(1, 2),
            t.to("meta"),
        ):
            args = original.copy()
            args[i] = bad
            with pytest.raises(ValueError, match="raw"):
                moe.shuffle_tp4_compact_weights(*args)
    original[0].is_shuffled = True
    with pytest.raises(ValueError, match="raw"):
        moe.shuffle_tp4_compact_weights(*original)
    original[0].is_shuffled = False
    moe.get_gfx = lambda: "gfx950"
    with pytest.raises(ValueError, match="raw"):
        moe.shuffle_tp4_compact_weights(*original)


@pytest.mark.parametrize("rows,direct", [(16, False), (48, True)])
def test_dispatch_rechecks_tuning_and_phase(moe, monkeypatch, rows, direct):
    # Metadata only. Stop at the GEMM boundaries; no kernel or device access.
    def tensor(*shape):
        return SimpleNamespace(
            shape=shape,
            device=torch.device("cuda:0"),
            is_cuda=True,
            dtype=torch.bfloat16,
            element_size=lambda: 1,
            is_contiguous=lambda: True,
            reshape=lambda *args: torch.empty(4, dtype=torch.uint8, device="meta"),
        )

    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.delenv("AITER_C16_PHASE2", raising=False)
    monkeypatch.setattr(torch.version, "hip", "stub")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    phase = SimpleNamespace(enabled=lambda: True, moe_args=lambda *args: None)
    monkeypatch.setitem(sys.modules, "_cpu", SimpleNamespace(c16_phase2=phase))
    calls = []

    class ReachedGemm2(Exception):
        pass

    def gemm(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise ReachedGemm2

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.grouped_gemm_mxfp4",
        SimpleNamespace(flydsl_grouped_gemm_a8w4_masked=gemm),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.moe_kernels",
        SimpleNamespace(
            flydsl_moe_fused_ep_route_quant_compact=None,
            flydsl_moe_fused_quant_preshuffle=lambda *a, **kw: (None, None),
            flydsl_moe_topids_to_rows=None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.kernels.moe_route_maps",
        SimpleNamespace(MAX_ROUTE_BUCKETS=512),
    )
    moe._grouped_weight_uint8 = lambda w: w
    moe._use_fused_quant_preshuffle = lambda *a, **kw: False
    moe.fused_route_psum_remap = lambda *a, **kw: (None,) * 4
    moe._c16_route_psum = lambda *a: (None,) * 3
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: empty(4, device="meta"))

    def dispatch():
        return moe.tp4_compact_moe(
            tensor(rows, 5120),
            tensor(384, 1152, 2560),
            tensor(384, 5120, 288),
            tensor(rows, 6),
            tensor(rows, 6),
            w1_scale=tensor(384, 36, 5120),
            w2_scale=tensor(384, 160, 640),
            activation=moe.ActivationType.Silu,
            swiglu_limit=0,
            decode=True,
            defer_gather_reduce=True,
        )

    with pytest.raises(ReachedGemm2):
        dispatch()
    assert [call["K"] for call in calls] == [5120, 576]
    for call in calls:
        assert call["tp4_compact"] is True
        assert call["c16_direct"] is direct
    monkeypatch.setenv("AITER_GROUPED_GEMM_MXFP4_EXT", "0")
    with pytest.raises(ValueError, match="tuning"):
        dispatch()
    monkeypatch.delenv("AITER_GROUPED_GEMM_MXFP4_EXT")
    phase.enabled = lambda: False
    with pytest.raises(ValueError, match="deferred"):
        dispatch()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-p", "no:cacheprovider"]))
