# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The triton backend of ``mla_sparse_prefill`` on gfx950: its output, and when
``backend=None`` takes it.

Runs in CI from the explicit list in ``.github/scripts/split_tests.sh``
(``aiter_test.sh`` runs ``tests/test_*.py`` through pytest), because
``op_tests/test_mla_sparse_prefill.py``'s default sweep never reaches these
cases. The inputs, the reference and the arch query are the op test's.
"""

import math
import sys

import pytest
import torch

import aiter
import aiter.ops.mla_sparse_prefill as msp
from aiter.ops.mla_sparse_prefill import mla_sparse_prefill
from op_tests.test_mla_sparse_prefill import (
    _get_gpu_arch,
    _make_inputs,
    pa_prefill_sparse,
    run_mla_sparse_prefill,
)

_SCALE = 1.0 / math.sqrt(512)
# The fewest query rows backend=None sends to triton (``backend``'s docstring).
_MIN_ROWS = 512
# A row count that is not a multiple of 64: bh64 cannot run it, so H=64 takes
# mla_gluon's single-pass regime.
_H64_ROWS = 300


def _require_triton_backend():
    if _get_gpu_arch() != "gfx950" or pa_prefill_sparse is None:
        pytest.skip("the triton backend needs gfx950 and Triton >= 3.6")


def _h32_min_rows():
    """The fewest query rows of an H=32 call that mla_gluon runs in its
    single-pass regime on this GPU: its gfx950 config's rows per CU, times the
    CUs."""
    from aiter.ops.triton.gluon.mla_gluon import _bh32bn64_min_rows
    from aiter.ops.triton.utils.device_info import get_num_sms

    return _bh32bn64_min_rows(get_num_sms())


def _triton_inputs(h=32, n=_MIN_ROWS):
    """A one-source call of n rows at H = h, with a sink."""
    return _make_inputs(
        n=n,
        h=h,
        d=512,
        total_pages=2048,
        total_tokens=0,
        dtype=torch.bfloat16,
        topk=512,
        seed=42,
    )


@pytest.mark.parametrize("h", [32, 64])
def test_triton_backend(h):
    """backend="triton" against the op test's reference, at the H=32 bound
    (_h32_min_rows()) and at H=64 with a row count bh64 cannot run."""
    _require_triton_backend()
    row = run_mla_sparse_prefill(
        n=_h32_min_rows() if h == 32 else _H64_ROWS,
        h=h,
        d=512,
        total_pages=2048,
        total_tokens=0,
        prec="bf16",
        topk=512,
        backends=("triton",),
        bench=False,
    )
    assert "triton err" in row, row


def _named_backend(inputs):
    return aiter.get_mla_sparse_prefill_backend(
        inputs["q"],
        inputs["unified_kv"],
        inputs["kv_indices_extend"],
        inputs["attn_sink"],
    )


@pytest.mark.parametrize("h", [32, 64])
@pytest.mark.parametrize("case", ["no-sink", "sink", "short"])
def test_default_backend_gfx950(case, h):
    """backend=None runs triton for a sink-free H=32 call with one source and at
    least _TRITON_MIN_ROWS query rows, else opus: with a sink, with one row fewer
    ("short") or at H=64. get_mla_sparse_prefill_backend names the same one."""
    _require_triton_backend()
    rows = max(_MIN_ROWS, _h32_min_rows())
    inputs = _triton_inputs(h, _MIN_ROWS - 1 if case == "short" else rows)
    if case != "sink":
        inputs["attn_sink"] = None
    backend = "triton" if case == "no-sink" and h == 32 else "opus"
    expected = mla_sparse_prefill(**inputs, softmax_scale=_SCALE, backend=backend)
    assert torch.equal(mla_sparse_prefill(**inputs, softmax_scale=_SCALE), expected)
    assert _named_backend(inputs) == backend


_REGIME = "single-pass regime bh32bn64"


def _rejected_call(case):
    """A call the triton backend refuses, and the refusal's text:
    q not of [T, H, 512], or a call pa_prefill_sparse would not run in
    mla_gluon's single-pass regime."""
    inputs = _triton_inputs(n=_h32_min_rows())
    q = inputs["q"]
    if case == "q-d576":
        wide = torch.empty(*q.shape[:2], 576, dtype=q.dtype, device=q.device)
        return dict(inputs, q=wide), "needs q of"
    if case == "q-4d":
        return dict(inputs, q=q.unsqueeze(1)), "needs q of"
    if case == "strided-q":
        strided_q = torch.empty(
            *q.shape[:2], 2 * q.shape[2], dtype=q.dtype, device=q.device
        )[..., ::2]
        strided_q.copy_(q)
        return dict(inputs, q=strided_q), _REGIME
    if case == "3d-kv":
        kv = inputs["unified_kv"].unsqueeze(1)
        return dict(inputs, unified_kv=kv), _REGIME
    if case == "empty-pool":
        return dict(inputs, unified_kv=inputs["unified_kv"][:0]), _REGIME
    if case == "h32-few-rows":
        return _triton_inputs(n=_h32_min_rows() - 1), _REGIME
    assert case == "h64-bh64-rows"
    return _triton_inputs(h=64, n=256), _REGIME


@pytest.mark.parametrize(
    "case",
    [
        "q-d576",
        "q-4d",
        "strided-q",
        "3d-kv",
        "empty-pool",
        "h32-few-rows",
        "h64-bh64-rows",
    ],
)
def test_triton_backend_rejects(case):
    """backend="triton" raises for a q that is not [T, H, 512], and for a call
    that pa_prefill_sparse would not run in mla_gluon's single-pass regime: q
    with inner stride 2, a unified_kv that is not 2-D, an empty pool, H=32 one row
    below the bound, and H=64 at a row count bh64 runs (a multiple of 64 and of
    the XCDs)."""
    _require_triton_backend()
    call, match = _rejected_call(case)
    with pytest.raises(RuntimeError, match=match):
        mla_sparse_prefill(**call, softmax_scale=_SCALE, backend="triton")


def test_default_backend_without_gluon(monkeypatch):
    """backend=None runs opus where pa_prefill_sparse cannot be imported, and
    get_mla_sparse_prefill_backend says so."""
    if _get_gpu_arch() != "gfx950":
        pytest.skip("the triton backend serves gfx950 only")
    # enough rows for triton where it is available, so that opus is the fallback
    rows = _MIN_ROWS if pa_prefill_sparse is None else max(_MIN_ROWS, _h32_min_rows())
    inputs = _triton_inputs(n=rows)
    inputs["attn_sink"] = None
    expected = mla_sparse_prefill(**inputs, softmax_scale=_SCALE, backend="opus")
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.attention.pa_prefill_sparse", None
    )
    msp._pa_prefill_sparse_module.cache_clear()
    try:
        assert torch.equal(mla_sparse_prefill(**inputs, softmax_scale=_SCALE), expected)
        assert _named_backend(inputs) == "opus"
    finally:
        msp._pa_prefill_sparse_module.cache_clear()
