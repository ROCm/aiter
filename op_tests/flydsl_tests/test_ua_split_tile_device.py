# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Packed BN64 per-tile split policy (AITER_UA_SPLIT_POLICY=tile) on device.

Each q tile picks s_tile from its causal KV tile count and the batch's tile cost, reduced in the kernel's
sequence scan. Live splits write s_tile into their workspace row's marker dword; it must equal the host mirror
_split_tile_s for every (token, head) row, and never exceed grid y (S_cap). Output stays finite and close to
the host policy's. Run also with AITER_UA_WS_NAN_FILL=1: dead splits store nothing and combine never reads them.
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
_GET_KERNEL = K._get_kernel

# (Hq, Hkv, q_lens, kv_lens)
CASES = [
    (8, 1, [256, 8192], [70256, 10192]),
    (8, 2, [333, 1777, 5003], [340, 5874, 35002]),
    (12, 2, [512, 1, 1, 700], [9000, 3000, 12000, 4000]),
    (24, 4, [2048] + [1] * 32, [67584] + [32768] * 32),
    (8, 1, [512] * 2 + [1] * 40, [512] * 2 + [4000] * 40),
    (8, 1, [64] * 20, [8064] * 20),
]


def _ref_markers(ql, kl, hq, hkv):
    bq = 128 // (hq // hkv)
    tot = K._split_tile_cost_total(ql, kl, bq, hkv)
    s_cap = K._split_tile_scap(max(kl), max(ql), sum(ql), len(ql), hkv)
    s_cap = K._cap_splits_for_workspace(s_cap, sum(ql), hq, D)
    per_tok = []
    for q, kv in zip(ql, kl):
        for t in range(q):
            j = t // bq
            c = min(-(-(kv - q + (j + 1) * bq) // 64), -(-kv // 64))
            per_tok.append(K._split_tile_s(c, tot, s_cap))
    return torch.tensor(per_tok, dtype=torch.int32), s_cap


def _run(case, ql, kl, policy, monkeypatch):
    monkeypatch.setattr(K, "_SPLIT_POLICY", policy)
    # Keep tile coverage on cases the grid-fill gate would route to host: the grid-fill gate is tested separately.
    monkeypatch.setattr(K, "_SPLIT_TILE_MAX_WGS", 1 << 30)
    seen = {}

    def _spy(*a, **kw):
        kernel = _GET_KERNEL(*a, **kw)
        seen["s_cap"] = kw.get("num_kv_splits", 1)

        def _call(*ca, **ckw):
            seen["ws"] = ckw.get("workspace")
            return kernel(*ca, **ckw)

        return _call

    monkeypatch.setattr(K, "_get_kernel", _spy)
    out = case["out"]
    out.fill_(float("nan"))
    B.call_ua(case, "flydsl", ql, kl, SCALE)
    torch.cuda.synchronize()
    return out.clone(), seen


@pytest.mark.parametrize("hq,hkv,ql,kl", CASES)
def test_ua_split_tile_markers(hq, hkv, ql, kl, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")
    case = B.make_case(ql, kl, hq, hkv, D, 16)
    ref, s_cap = _ref_markers(ql, kl, hq, hkv)
    if s_cap < 2:
        pytest.skip("bound picks no split")
    out, seen = _run(case, ql, kl, "tile", monkeypatch)
    assert seen["s_cap"] == s_cap
    assert not torch.isnan(out.float()).any()

    rows = seen["ws"].view(sum(ql), s_cap, hq, _splitk_ws_row_dwords(D))
    marker = rows[:, 0, :, D // 2 + 2].contiguous().view(torch.int32).cpu()
    assert torch.equal(marker, ref[:, None].expand(-1, hq))
    assert int(marker.max()) <= s_cap

    host, _ = _run(case, ql, kl, "host", monkeypatch)
    # Different split boundaries round the bf16 partials differently; 2e-2 saw one 0.029 outlier in 2M.
    torch.testing.assert_close(out.float(), host.float(), atol=5e-2, rtol=5e-2)


def _split_tile_routed(ql, kl, hq, hkv, monkeypatch, max_wgs):
    monkeypatch.setattr(K, "_SPLIT_POLICY", "tile")
    monkeypatch.setattr(K, "_SPLIT_TILE_MAX_WGS", max_wgs)
    seen = {}

    def _spy(*a, **kw):
        seen["split_tile"] = kw.get("split_tile")
        return _GET_KERNEL(*a, **kw)

    monkeypatch.setattr(K, "_get_kernel", _spy)
    case = B.make_case(ql, kl, hq, hkv, D, 16)
    B.call_ua(case, "flydsl", ql, kl, SCALE)
    torch.cuda.synchronize()
    return seen["split_tile"]


def test_ua_split_tile_grid_fill_gate(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")
    ql, kl = [256, 8192], [70256, 10192]
    num_wgs = 1 * -(-sum(ql) // (128 // 8))
    # Grid at or below the threshold takes tile; a grid above it runs the host (single-pass or host-split) policy.
    assert _split_tile_routed(ql, kl, 8, 1, monkeypatch, num_wgs) is not None
    assert _split_tile_routed(ql, kl, 8, 1, monkeypatch, num_wgs - 1) is None
