# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Packed BN64 split-KV with grid y = S_cap above the runtime split count s.

Live splits (< s) write s into the workspace row's pad dword ml+2 (the marker); dead splits store nothing, and
combine reduces only splits below the marker. The output must equal the S_cap = s run bit for bit, with the
workspace prefilled with NaN or with finite poison (m=1e3, l=1) that an unmasked combine would fold in.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "op_benchmarks", "flydsl"))

import bench_ua_qwen38 as B

from aiter.ops.flydsl import unified_attention_kernels as K
from aiter.ops.flydsl.kernels.fmha_gfx950.pipeline import _splitk_ws_row_dwords

D = 256
SCALE = 0.0625
S_CAP = 16
_GET_KERNEL = K._get_kernel

# (Hq, Hkv, q_lens, kv_lens, s)
CASES = [
    (8, 1, [2048], [2048 + 32768], 4),
    (8, 2, [333, 1777, 5003], [340, 5874, 35002], 2),
    (12, 2, [512, 1, 1, 700], [9000, 3000, 12000, 4000], 8),
    (8, 1, [512], [3512], 16),
]


def _run(case, ql, kl, s, s_cap, fill, monkeypatch):
    """Run with s splits on an S_cap grid; return (out, workspace) after the launch."""
    monkeypatch.setattr(K, "_packed_kv_splits", lambda *a, **kw: s)
    # Forces the host count s; the per-tile policy (test_ua_split_tile_device.py) picks its own.
    monkeypatch.setattr(K, "_SPLIT_POLICY", "host")
    monkeypatch.setattr(K, "_SPLIT_SCAP_FORCE", s_cap)
    seen = {}
    get_kernel = _GET_KERNEL

    def _spy(*a, **kw):
        kernel = get_kernel(*a, **kw)
        seen["s_cap"] = kw.get("num_kv_splits", 1)

        def _call(*ca, **ckw):
            ws = ckw["workspace"]
            if fill == "nan":
                ws.fill_(float("nan"))
            elif fill == "poison":
                rows = ws.view(-1, _splitk_ws_row_dwords(D))
                rows.fill_(1.0)
                rows[:, D // 2] = 1e3
            seen["ws"] = ws
            seen["kv_splits"] = ckw["kv_splits"]
            return kernel(*ca, **ckw)

        return _call

    monkeypatch.setattr(K, "_get_kernel", _spy)
    out = case["out"]
    out.fill_(float("nan"))
    B.call_ua(case, "flydsl", ql, kl, SCALE)
    torch.cuda.synchronize()
    return out.clone(), seen


@pytest.mark.parametrize("hq,hkv,ql,kl,s", CASES)
def test_ua_split_kv_marker(hq, hkv, ql, kl, s, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")
    case = B.make_case(ql, kl, hq, hkv, D, 16)
    base, seen = _run(case, ql, kl, s, 0, None, monkeypatch)
    assert seen["s_cap"] == s and seen["kv_splits"] == s
    assert not torch.isnan(base.float()).any()

    for fill in ("nan", "poison"):
        out, seen = _run(case, ql, kl, s, S_CAP, fill, monkeypatch)
        assert seen["s_cap"] == S_CAP and seen["kv_splits"] == s
        assert torch.equal(out, base), fill

        total_q = sum(ql)
        rows = seen["ws"].view(total_q, S_CAP, hq, _splitk_ws_row_dwords(D))
        marker = rows[..., D // 2 + 2].contiguous().view(torch.int32)
        # Every token's live rows carry the marker s.
        assert (marker[:, :s] == s).all(), fill
        # Dead splits store nothing: their rows keep the prefill bit for bit.
        dead = rows[:, s:]
        if fill == "nan":
            assert torch.isnan(dead).all()
        else:
            assert (dead[..., : D // 2] == 1.0).all() and (
                dead[..., D // 2] == 1e3
            ).all()
