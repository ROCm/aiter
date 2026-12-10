# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w4_mxfp8's gfx950 dispatch without a GPU: which kernel a (monkeypatched) tuned
table, a padded M, an unrunnable row or a miss sends the public op to, the launch
parameters that reach the FlyDSL GEMM, and the calls it rejects. The FlyDSL launch is
recorded instead of run, and the tensors live on the CPU; the shipped CSVs are not read.
GPU numerics: op_tests/test_gemm_a8w4_mxscale_preshuffle.py."""

import pytest
import torch

import aiter.ops.flydsl.mxscale_preshuffle_kernels as mk
import aiter.ops.gemm_op_a8w4 as op
from aiter import dtypes
from aiter.ops.flydsl.gemm_tune import flydsl_gemm_mxscale_preshuffle_common as cat

ROW = "flydsl_mxpsh_32x64x128_F8_F4_B16_w0_x0_sk1"
# A split K = 2304 does not divide into: the row cannot run (5120, 2304).
UNRUNNABLE = "flydsl_mxpsh_32x512x256_F8_F4_B16_w0_x0_sk7"


def _padded_m(m, n, k, gl):
    """A stand-in for the C++ get_padded_m: 32 rows at level 0, 64 at level 1."""
    step = 32 if gl == 0 else 64
    return -(-m // step) * step


@pytest.fixture
def a8w4(monkeypatch):
    """gfx950 with 256 CUs, an injected tuned table, and launches recorded as
    (tile_m, tile_n, tile_k, waves_per_eu, xcd_swizzle, split_k, Out)."""
    table = {
        ("gfx950", 256, 32, 4608, 5120): {"libtype": "flydsl", "kernelName": ROW},
        ("gfx950", 256, 32, 5120, 2304): {
            "libtype": "flydsl",
            "kernelName": UNRUNNABLE,
        },
        ("gfx950", 256, 32, 1536, 5120): {"libtype": "asm", "kernelName": ROW},
    }
    launches = []

    def launch(A, B, a_scale, b_scale, Out, **kw):
        assert (kw["a_dtype"], kw["b_dtype"]) == ("fp8", "fp4")
        assert kw["a_scale_layout"] == kw["b_scale_layout"] == "mfma_tile"
        launches.append(
            tuple(
                kw[f]
                for f in (
                    "tile_m",
                    "tile_n",
                    "tile_k",
                    "waves_per_eu",
                    "xcd_swizzle",
                    "split_k",
                )
            )
            + (Out,)
        )
        return Out

    monkeypatch.setattr(op, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(op, "get_cu_num", lambda: 256)
    monkeypatch.setattr(op, "get_padded_m", _padded_m)
    monkeypatch.setattr(op, "warm_up_tuned_shape", lambda *a, **kw: True)
    monkeypatch.setattr(op, "_load_a8w4_mxscale_tuned", lambda tuned_file: table)
    monkeypatch.setattr(mk, "flydsl_mxscale_preshuffle_gemm", launch)
    op._a8w4_mxscale_kernel_name_gfx950.cache_clear()
    yield launches
    op._a8w4_mxscale_kernel_name_gfx950.cache_clear()


def _operands(m, n, k):
    """Row-major fp8 A, fp4 B and the shuffle_scale'd scale buffers (rows to 256)."""
    cols = -(-k // 256) * 8
    return (
        torch.empty(m, k, dtype=dtypes.fp8),
        torch.empty(n, k // 2, dtype=torch.uint8),
        torch.empty(-(-m // 256) * 256, cols, dtype=torch.uint8),
        torch.empty(-(-n // 256) * 256, cols, dtype=torch.uint8),
    )


def _params(name, m, n, k):
    return mk.a8w4_launch_params(name, m, n, k)


def test_exact_m_row_runs(a8w4):
    out = op.gemm_a8w4_mxfp8(*_operands(32, 4608, 5120))
    assert a8w4[-1][:6] == _params(ROW, 32, 4608, 5120)
    assert out.shape == (32, 4608) and out.dtype == dtypes.bf16


def test_padded_m_row_runs(a8w4):
    op.gemm_a8w4_mxfp8(*_operands(20, 4608, 5120))
    assert a8w4[-1][:6] == _params(ROW, 20, 4608, 5120)


@pytest.mark.parametrize("m,n,k", [(32, 5120, 2304), (32, 1536, 5120), (1, 4096, 512)])
def test_unusable_or_missing_row_runs_the_heuristic(a8w4, m, n, k):
    """A row that cannot run the shape, a non-FlyDSL row, and no row at all."""
    op.gemm_a8w4_mxfp8(*_operands(m, n, k))
    want = mk.pick_a8w4_kernel_name_gfx950(m, n, k)
    assert want is not None and a8w4[-1][:6] == _params(want, m, n, k)


def test_explicit_kernel_name_bypasses_the_table(a8w4):
    name = "flydsl_mxpsh_64x128x256_F8_F4_B16_w0_x0_sk1"
    op.gemm_a8w4_mxfp8(*_operands(32, 4608, 5120), kernelName=name)
    assert a8w4[-1][:6] == _params(name, 32, 4608, 5120)


def test_splitk_must_agree_with_the_kernel_name(a8w4):
    args = _operands(32, 4608, 5120)
    op.gemm_a8w4_mxfp8(*args, splitk=1)
    with pytest.raises(ValueError, match="disagrees"):
        op.gemm_a8w4_mxfp8(*args, splitk=2)


def test_out_and_dtype(a8w4):
    args = _operands(32, 4608, 5120)
    out = torch.empty(32, 4608, dtype=dtypes.fp16)
    assert op.gemm_a8w4_mxfp8(*args, out=out) is out
    assert a8w4[-1][6] is out
    assert op.gemm_a8w4_mxfp8(*args, dtype=dtypes.fp16).dtype == dtypes.fp16
    empty = torch.empty(0, 4608, dtype=dtypes.bf16)
    assert op.gemm_a8w4_mxfp8(*_operands(0, 4608, 5120), out=empty) is empty


@pytest.mark.parametrize(
    "m,n,k,kw,exc,match",
    [
        (32, 4608, 5120, {"a_preshuffle": True}, NotImplementedError, "row-major A"),
        (32, 4624, 5120, {}, NotImplementedError, "N % 32"),
        (32, 4608, 5120, {"dtype": torch.float32}, NotImplementedError, "dtype"),
        (
            32,
            4608,
            5120,
            {"out": torch.empty(16, 4608, dtype=dtypes.bf16)},
            ValueError,
            "out must be",
        ),
        (
            32,
            4608,
            5120,
            {"kernelName": "flydsl_mxpsh_32x64x128_F8_F8_B16_w0_x0_sk1"},
            ValueError,
            "not an a8w4",
        ),
    ],
)
def test_rejected_calls(a8w4, m, n, k, kw, exc, match):
    with pytest.raises(exc, match=match):
        op.gemm_a8w4_mxfp8(*_operands(m, n, k), **kw)
    assert not a8w4


def test_short_scale_buffer_is_rejected(a8w4):
    a, b, sa, sb = _operands(32, 4608, 5120)
    with pytest.raises(ValueError, match="a_scale holds"):
        op.gemm_a8w4_mxfp8(a, b, sa[:16], sb)
    assert not a8w4


def test_launch_params_are_cached():
    mk.a8w4_launch_params.cache_clear()
    for _ in range(3):
        mk.a8w4_launch_params(ROW, 32, 4608, 5120)
    info = mk.a8w4_launch_params.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_a8w4_ids_follow_the_existing_catalog():
    """(fp8, fp4) entries are numbered after every base entry of the older combos,
    so the kernel ids tuned CSVs record keep their meaning."""
    base = {i: ki for i, ki in cat.kernels_list.items() if i < cat.KERNEL_ID_BASE_8WAVE}
    a8w4 = {i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) == ("fp8", "fp4")}
    older = [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) != ("fp8", "fp4")]
    assert a8w4 and min(a8w4) > max(older)
    derived = [
        ki
        for ki in cat.kernels_list.values()
        if (ki.a_dtype, ki.b_dtype) == ("fp8", "fp4")
    ]
    assert len(derived) == len(a8w4), "no _fsk / _pf variant of an a8w4 kernel"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
