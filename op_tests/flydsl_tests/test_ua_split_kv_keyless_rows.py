# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression: FlyDSL head-256 FP8 causal split-KV with q-blocks straddling a 64-token tile boundary.

Rows that see no key in the last split must store l=0 (not inf), else combine yields 0*inf=NaN.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "op_benchmarks", "flydsl"))

import bench_ua_qwen38 as B

from aiter.ops.flydsl import unified_attention_kernels as K

D = 256
SCALE = 0.0625

# (Hq, Hkv, q, ctx, page)
CASES = [
    (8, 1, 512, 3000, 16),
    (8, 1, 512, 3000, 64),
    (8, 1, 2048, 3000, 16),
    (8, 2, 2048, 3000, 16),
    (8, 2, 1024, 3000, 16),
    (16, 1, 512, 3004, 16),
    (8, 1, 512, 3010, 16),
    (8, 1, 512, 5, 16),
    (8, 1, 100, 3000, 16),
    # controls
    (8, 1, 512, 3008, 16),
    (6, 1, 512, 3000, 16),
    (3, 1, 512, 3000, 16),
]


@pytest.mark.parametrize("splits", [8, 16])
@pytest.mark.parametrize("hq,hkv,q,ctx,page", CASES)
def test_ua_split_kv_keyless_rows(hq, hkv, q, ctx, page, splits, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")
    ql, kl = [q], [ctx + q]
    case = B.make_case(ql, kl, hq, hkv, D, page)
    ref = B.reference(case, ql, kl, SCALE)
    atol = B.FP8_REL_ERR * ref.abs().max().item()
    monkeypatch.setattr(K, "_packed_kv_splits", lambda *a, **kw: splits)
    case["out"].fill_(float("nan"))
    try:
        B.call_ua(case, "flydsl", ql, kl, SCALE)
    except RuntimeError as e:
        if "does not support this configuration" in str(e):
            pytest.skip("flydsl declined")
        raise
    torch.cuda.synchronize()
    out = case["out"].float()
    assert not torch.isnan(out).any()
    assert (out - ref).abs().max().item() <= atol
