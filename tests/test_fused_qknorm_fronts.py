# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which entry takes a fused_qknorm_idxrqknorm call that one of the wrapper's two fronts
could serve: the raw NVFP4 front, a parked QKV front (gemm_a8w8_qkv_front), or the
generic HIP entry. A check_only call (fused_qknorm_idxrqknorm_supports) must launch
nothing and leave a parked front parked; a call with qkv_partials must reach the entry
that reduces them. No GPU: the entries are mocks, the arch is patched.
"""

from unittest.mock import Mock

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

import torch

from aiter.ops import fused_qknorm_idxrqknorm as op
from aiter.ops import gemm_a8w8_qkv_front as front

N, BF16 = 4, torch.bfloat16


@pytest.fixture
def call(monkeypatch):
    """The MiniMax-M3 TP4 NVFP4 insert call (both fronts take this shape), with every
    entry replaced by a mock."""
    w = torch.zeros(128, dtype=BF16)
    kv = torch.zeros(2, 2 * 9216, dtype=torch.uint8)
    slots = torch.arange(N)
    args = (
        torch.zeros(N, front.N, dtype=BF16), w, w, torch.zeros(8, 64, dtype=BF16), slots,
        16, 1, 64, 1e-6, w, w, 1, slots, kv, kv, torch.zeros(2, 9216, dtype=torch.uint8), 128,
        torch.zeros(N, 2048, dtype=BF16), torch.zeros(N, 128, dtype=torch.float8_e4m3fn),
        slots,
    )  # fmt: skip
    kwargs = {
        "kv_cache_dtype": "nvfp4",
        "index_cache_dtype": "nvfp4",
        "k_scale": torch.ones(1),
        "v_scale": torch.ones(1),
    }
    monkeypatch.setattr(op, "get_gfx_runtime", lambda: "gfx950")
    mocks = Mock()
    mocks.raw.return_value = True
    monkeypatch.setattr(op, "_fused_qknorm_idxrqknorm_hip", mocks.hip)
    monkeypatch.setattr(op, "_nvfp4_raw_front", mocks.raw)
    monkeypatch.setattr(front, "run_deferred", mocks.deferred)
    monkeypatch.setattr(front._STATE, "deferred", None, raising=False)
    return mocks, args, kwargs


def park(qkv):
    d = front._Deferred(
        qkv.shape[0], qkv.data_ptr(), front.TIER_COOP, front.DEFAULT_KS, *[None] * 5
    )
    front._STATE.deferred = d
    return d


def entries(mocks):
    return [c[0] for c in mocks.method_calls]


def test_plain_call_takes_the_raw_front(call):
    mocks, args, kwargs = call
    op.fused_qknorm_idxrqknorm(*args, **kwargs)
    assert entries(mocks) == ["raw"]


def test_check_only_reaches_only_the_generic_entry(call):
    mocks, args, kwargs = call
    assert op.fused_qknorm_idxrqknorm_supports(*args, **kwargs) is True
    assert entries(mocks) == ["hip"]
    assert mocks.hip.call_args.args[-2:] == (None, True)  # qkv_partials, check_only


def test_qkv_partials_reach_the_generic_entry(call):
    mocks, args, kwargs = call
    partials = torch.zeros(2, N, front.N)
    op.fused_qknorm_idxrqknorm(*args, **kwargs, qkv_partials=partials)
    assert entries(mocks) == ["hip"]
    assert mocks.hip.call_args.args[-2] is partials


def test_check_only_leaves_a_parked_front_parked(call):
    mocks, args, kwargs = call
    d = park(args[0])
    assert op.fused_qknorm_idxrqknorm_supports(*args, **kwargs) is True
    assert front._STATE.deferred is d
    assert entries(mocks) == ["hip"]


def test_real_call_takes_a_parked_front(call):
    mocks, args, kwargs = call
    d = park(args[0])
    op.fused_qknorm_idxrqknorm(*args, **kwargs)
    assert front._STATE.deferred is None
    assert entries(mocks) == ["deferred"] and mocks.deferred.call_args.args[0] is d
