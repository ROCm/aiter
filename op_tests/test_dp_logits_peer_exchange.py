# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for pure-FlyDSL gfx1250 DP-sharded logits peer exchange."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import torch
except ImportError:
    torch = None

try:
    import flydsl  # noqa: F401

    _DP_EX_DEPS = torch is not None and torch.cuda.is_available()
except ImportError:
    _DP_EX_DEPS = False

if _DP_EX_DEPS:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.ops.flydsl.kernels import dp_logits_peer_exchange_gfx1250 as dp_ex
else:
    CustomAllreduce = None
    dp_ex = None

pytestmark = pytest.mark.skipif(
    not _DP_EX_DEPS,
    reason="DP logits peer exchange requires FlyDSL",
)


def _make_stub_ca(*, payload_max: int = 206 * 1024 * 1024, ws: int = 4, rank: int = 0):
    ca = object.__new__(CustomAllreduce)
    ca.disabled = False
    ca.world_size = ws
    ca.rank = rank
    ca.device = torch.device("cpu")
    ca._dp_peer_ex_ptrs = [0x1000 * (i + 1) for i in range(ws)]
    ca._dp_peer_ex_payload_max = payload_max
    ca._dp_peer_ex_sync_off = payload_max
    return ca


def test_should_dp_logits_peer_exchange_gates():
    ca = _make_stub_ca(payload_max=206 * 1024 * 1024, ws=4)
    # Standard DeepSeek-V4.1 C256 decode: max_rows=336, vshard=32320, bf16 (86.88 MB <= 206 MiB)
    assert ca.should_dp_logits_peer_exchange(336, 32320, torch.bfloat16) is True
    assert ca.should_dp_logits_peer_exchange(768, 32320, torch.bfloat16) is True
    assert ca.should_dp_logits_peer_exchange(0, 32320, torch.bfloat16) is True
    # Overflow past 206 MiB payload cap -> clean fallback False
    assert ca.should_dp_logits_peer_exchange(900, 32320, torch.bfloat16) is False
    # Non-8-element-aligned vshard -> False
    assert ca.should_dp_logits_peer_exchange(36, 32324, torch.bfloat16) is False
    # Unsupported dtype -> False
    assert ca.should_dp_logits_peer_exchange(36, 32320, torch.float32) is False
    # Uninitialized ptrs -> False
    ca._dp_peer_ex_ptrs = None
    assert ca.should_dp_logits_peer_exchange(36, 32320, torch.bfloat16) is False


def test_seal_and_precompile_multi_instance_isolation(monkeypatch):
    dp_ex.reset_dp_logits_peer_exchange_stats()
    dp_ex.seal_dp_logits_peer_exchange(False)
    saved_launchers = dict(dp_ex._LAUNCHERS)
    dp_ex._LAUNCHERS.clear()

    compiled_calls: list[int] = []

    def fake_make_kernel(*, world_size: int, max_iters: int = 0):
        return SimpleNamespace(ws=world_size, max_iters=max_iters)

    def fake_run_compiled(fn, *_args, **_kwargs):
        if getattr(fn, "_cf", None) is None:
            compiled_calls.append(fn.ws)
            fn._cf = object()

    monkeypatch.setattr(dp_ex, "_make_dp_logits_peer_exchange_kernel", fake_make_kernel)
    monkeypatch.setattr(dp_ex, "_run_compiled", fake_run_compiled)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: None)

    try:
        out = torch.empty((0, 32), dtype=torch.bfloat16)
        # Precompile ws=2 and seal (as communicator 1 would do at init)
        assert dp_ex.launch_dp_logits_peer_exchange(
            out, [1, 2], 1024, 0, 0, 0, 1, precompile=True
        )
        dp_ex.seal_dp_logits_peer_exchange(True)
        assert dp_ex.dp_logits_peer_exchange_stats()["hits"] == 0

        # Non-precompile launch on uncompiled ws=4 MUST decline without compiling
        assert (
            dp_ex.launch_dp_logits_peer_exchange(
                out, [1, 2, 3, 4], 1024, 0, 4, 4, 8, precompile=False
            )
            is False
        )
        assert compiled_calls == [2]
        assert dp_ex.dp_logits_peer_exchange_stats()["sealed_fallbacks"] == 1

        # Second communicator init with precompile=True for ws=4 succeeds cleanly even while sealed
        assert dp_ex.launch_dp_logits_peer_exchange(
            out, [1, 2, 3, 4], 1024, 0, 0, 0, 1, precompile=True
        )
        assert compiled_calls == [2, 4]

        # Subsequent runtime launch on ws=4 hits in-memory _cf cleanly
        assert dp_ex.launch_dp_logits_peer_exchange(
            out, [1, 2, 3, 4], 1024, 0, 4, 4, 8, precompile=False
        )
        assert dp_ex.dp_logits_peer_exchange_stats()["hits"] == 1
    finally:
        dp_ex._LAUNCHERS.clear()
        dp_ex._LAUNCHERS.update(saved_launchers)
        dp_ex.seal_dp_logits_peer_exchange(False)
        dp_ex.reset_dp_logits_peer_exchange_stats()


@pytest.mark.skipif(
    torch is None or not torch.cuda.is_available(), reason="Requires gfx1250 GPU"
)
def test_gpu_zero_ulp_and_cudagraph_replay(monkeypatch):
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx1250":
        pytest.skip("Requires gfx1250")
    monkeypatch.setenv("AITER_DP_LOGITS_SYNC_MAX_ITERS", "200000")
    dp_ex.seal_dp_logits_peer_exchange(False)
    dp_ex.reset_dp_logits_peer_exchange_stats()

    dev = torch.device("cuda", 0)
    ws = 4
    payload_bytes = 96 * 1024 * 1024
    sync_off = payload_bytes
    bufs = [
        torch.zeros(
            payload_bytes + dp_ex.SYNC_REGION_BYTES, dtype=torch.uint8, device=dev
        )
        for _ in range(ws)
    ]
    ptrs = [b.data_ptr() for b in bufs]

    def preset_peer_sync(rank: int, target_phase: int):
        sync_i64 = bufs[rank][sync_off : sync_off + dp_ex.SYNC_REGION_BYTES].view(
            torch.int64
        )
        for p in range(ws):
            if p != rank:
                sync_i64[dp_ex.SYNC_OFF_START // 8 + p] = target_phase
                sync_i64[dp_ex.SYNC_OFF_END // 8 + p] = target_phase

    phases = [0] * ws
    for vshard in (64, 32320):
        for max_rows, loc_rows in [(36, [36, 24, 0, 1]), (144, [144, 120, 144, 96])]:
            shards = []
            for p in range(ws):
                sh = torch.randn(
                    (ws * max_rows, vshard), dtype=torch.bfloat16, device=dev
                )
                bufs[p][: sh.nbytes].copy_(sh.view(torch.uint8).reshape(-1))
                shards.append(sh)
            ref = torch.cat(shards, dim=1)
            for r in range(ws):
                phases[r] += 1
                preset_peer_sync(r, phases[r])
                lr = loc_rows[r]
                out = torch.empty((lr, ws * vshard), dtype=torch.bfloat16, device=dev)
                assert dp_ex.launch_dp_logits_peer_exchange(
                    out, ptrs, sync_off, r, max_rows, lr, vshard // 8
                )
                torch.cuda.synchronize()
                assert torch.equal(out, ref[r * max_rows : r * max_rows + lr])

    # Verify CUDAGraph capture & replay on rank 1
    r = 1
    max_rows, lr, vshard = 36, 30, 32320
    shards = []
    for p in range(ws):
        sh = torch.randn((ws * max_rows, vshard), dtype=torch.bfloat16, device=dev)
        bufs[p][: sh.nbytes].copy_(sh.view(torch.uint8).reshape(-1))
        shards.append(sh)
    ref = torch.cat(shards, dim=1)[r * max_rows : r * max_rows + lr]
    out_cg = torch.empty((lr, ws * vshard), dtype=torch.bfloat16, device=dev)
    cap_st = torch.cuda.Stream(device=dev)
    # Pre-seed high phase so 3 graph replays advance local_phase monotonically without blocking on single-GPU
    preset_peer_sync(r, phases[r] + 10)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_st):
        dp_ex.launch_dp_logits_peer_exchange(
            out_cg, ptrs, sync_off, r, max_rows, lr, vshard // 8, stream=cap_st
        )
    with torch.cuda.stream(cap_st):
        for _ in range(3):
            out_cg.zero_()
            g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
