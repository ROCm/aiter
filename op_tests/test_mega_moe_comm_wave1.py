# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for gfx1250 MegaMoE Wave-1 communication and combine paths."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import torch
except ImportError:
    torch = None

try:
    importlib.import_module("flydsl")
    importlib.import_module("mori")

    _MEGA_MOE_DEPS = torch is not None and torch.cuda.is_available()
except ImportError:
    _MEGA_MOE_DEPS = False

if _MEGA_MOE_DEPS:
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as mega_moe_mod
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.combine_dep4 import (
        DIRECT_ADAPTIVE_WIDTHS,
        DIRECT_BLOCK_THREADS,
        combine_direct_block_threads,
        combine_direct_reduce_blocks,
    )
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import combine_dep4
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.transport import _EpDispatcher

    Routing = combine_dep4.Routing
else:
    mega_moe_mod = None
    DIRECT_ADAPTIVE_WIDTHS = ()
    DIRECT_BLOCK_THREADS = ()
    combine_direct_block_threads = None
    combine_direct_reduce_blocks = None
    combine_dep4 = None
    _EpDispatcher = None
    Routing = None

pytestmark = pytest.mark.skipif(
    not _MEGA_MOE_DEPS,
    reason="MegaMoE gfx1250 requires FlyDSL and mori",
)


def test_adaptive_combine_widths_and_monotonic_schedule():
    assert DIRECT_ADAPTIVE_WIDTHS == (64, 128, 256, 512)
    assert DIRECT_BLOCK_THREADS == 512
    # At hidden_dim=5120, cu_num=256:
    #   1..128   -> 64
    #   129..204 -> 128
    #   205..408 -> 256 (covers C256 decode sweet spot 240, 288, 336, 384)
    #   >=409    -> 512
    expected = [
        (1, 64),
        (36, 64),
        (72, 64),
        (120, 64),
        (128, 64),
        (144, 128),
        (192, 128),
        (204, 128),
        (205, 256),
        (240, 256),
        (288, 256),
        (336, 256),
        (384, 256),
        (408, 256),
        (409, 512),
        (512, 512),
    ]
    prev = 0
    for m, want_bt in expected:
        bt = combine_direct_block_threads(5120, m, 256)
        assert bt == want_bt, f"M={m}: got bt={bt}, want {want_bt}"
        assert bt in DIRECT_ADAPTIVE_WIDTHS
        assert bt >= prev
        prev = bt
        blocks = combine_direct_reduce_blocks(5120, m, bt)
        assert blocks * bt >= m * (5120 // 8)


@pytest.mark.parametrize(
    "scoped,rows,cap,bt,fast",
    [
        (False, 240, None, 512, False),
        (True, 128, None, 64, True),  # Four ranks reach the default cap of 512.
        (True, 129, None, 128, False),
        (True, 240, None, 256, False),
        (True, 240, 960, 256, True),
    ],
)
def test_post_sync_shared_event_ordering_and_stats(
    monkeypatch, scoped, rows, cap, bt, fast
):
    from contextlib import nullcontext

    from aiter.ops.flydsl import dep4

    combine_dep4.reset_combine_stats()
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    if cap is None:
        monkeypatch.delenv("AITER_COMBINE_FAST_SYNC_MAX_EFF_RECV", raising=False)
    else:
        monkeypatch.setenv("AITER_COMBINE_FAST_SYNC_MAX_EFF_RECV", str(cap))
    monkeypatch.setenv("AITER_COMBINE_ADAPTIVE_BLOCK", "1")
    monkeypatch.setenv("AITER_COMBINE_FAST_SYNC", "1")

    call_log: list[str] = []

    def fake_run_compiled(fn, *_args, **_kwargs):
        call_log.append(f"kernel:{fn}")

    monkeypatch.setattr(combine_dep4, "_run_compiled", fake_run_compiled)

    stage = object.__new__(combine_dep4._FusedScatterCombine)
    stage.config = SimpleNamespace(hidden_dim=5120, rank=0, world_size=4, topk=6)
    stage._post_norm = False
    stage._track_tickets = False
    stage._cu_num = 256
    stage._max_persistent_blocks = 248
    stage._max_shared_wait_blocks = 112
    stage._sync_state = torch.zeros(16, dtype=torch.int64)
    stage._sync = "sync_plain"
    stage._sync_with_shared = "sync_sh"
    stage._sync_with_shared_fast = "sync_sh_fast"
    stage._direct_reduces_by_bt = {
        (True, bt): f"direct_reduce_bt{bt}" for bt in DIRECT_ADAPTIVE_WIDTHS
    }
    out_buf = torch.empty((300, 5120), dtype=torch.bfloat16, device="cuda")
    stage.res = SimpleNamespace(
        arena=SimpleNamespace(handle=123, local_ptr=lambda _name: 456),
        combine_output=out_buf,
        output=lambda n: out_buf[:n],
    )

    fake_stream = MagicMock(device=out_buf.device)
    fake_stream.wait_event.side_effect = lambda _ev: call_log.append("wait_event")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: fake_stream)

    shared = out_buf.new_empty((rows, 5120))
    routing = SimpleNamespace(token_count=rows)
    reduce_call = f"kernel:direct_reduce_bt{bt}"
    with dep4.decode_scope() if scoped else nullcontext():
        # The deferred event must be consumed between sync and reduction.
        ev = object()
        stage.finish(
            routing, 0, shared_add=shared, shared_ready_published=False, shared_ready=ev
        )
        assert call_log == ["kernel:sync_plain", "wait_event", reduce_call]
        fake_stream.wait_event.assert_called_once_with(ev)

        call_log.clear()
        stage.finish(
            routing,
            0,
            shared_add=shared,
            shared_ready_published=True,
            shared_ready=None,
        )
        sync = "kernel:sync_sh_fast" if fast else "kernel:sync_sh"
        assert call_log == [sync, reduce_call]
    st = combine_dep4.combine_stats()
    assert st["post_sync_event_waits"] == 1
    assert st["fast_sync_hits"] == int(fast)
    assert st["adaptive_bt_hits"] == ({bt: 2} if scoped else {})


def test_transport_defers_event_only_when_combine_supports_post_sync(monkeypatch):
    order: list[str] = []
    fake_stream = MagicMock()
    fake_stream.wait_event.side_effect = lambda _ev: order.append("caller_wait_event")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: fake_stream)

    class PostSyncStage:
        adds_shared = True
        supports_shared_ready_publish = True
        waits_shared_ready_after_sync = True

        def finish(self, routing, quant_bits, expert_out=None, **kw):
            assert kw.get("shared_ready") is not None
            order.append("stage_finish_with_event")
            return torch.zeros((routing.token_count, 16), dtype=torch.bfloat16)

    tp = object.__new__(_EpDispatcher)
    tp._combine = PostSyncStage()
    routing = SimpleNamespace(token_count=8)
    shared = torch.zeros((8, 16), dtype=torch.bfloat16)
    tp.combine(routing, 0, shared_add=shared, shared_ready=object())
    assert order == ["stage_finish_with_event"]


def test_ensure_compiled_preloads_shared_publish_for_decode_graph_capture(monkeypatch):
    monkeypatch.setenv("AITER_MEGA_EVENTLESS_SHARED", "1")
    monkeypatch.setenv("AITER_COMBINE_FAST_SYNC", "1")
    monkeypatch.setenv("AITER_COMBINE_ADAPTIVE_BLOCK", "0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: None)

    preloaded: list[object] = []
    monkeypatch.setattr(
        combine_dep4,
        "_preload_compiled",
        lambda fn, *_a, **_k: preloaded.append(fn),
    )

    stage = object.__new__(combine_dep4._FusedScatterCombine)
    stage.config = SimpleNamespace(rank=0)
    stage._post_norm = False
    stage._track_tickets = False
    stage._preloaded = set()
    stage._sync_state = torch.zeros(16, dtype=torch.int64)
    stage._shared_publish = SimpleNamespace(name="shared_publish")
    stage._sync_with_shared = SimpleNamespace(name="sync_with_shared")
    stage._sync_with_shared_fast = SimpleNamespace(name="sync_with_shared_fast")
    stage.res = SimpleNamespace(
        arena=SimpleNamespace(handle=123, local_ptr=lambda _k: 456),
        combine_output=torch.zeros((4, 16), dtype=torch.bfloat16),
    )

    # Even when an eager warmup step passes wait_shared_flag=False (because
    # eventless shared is restricted to decode graph capture), ensure_compiled
    # MUST preload _shared_publish, _sync_with_shared, and _sync_with_shared_fast.
    stage.ensure_compiled(0, True, wait_shared_flag=False)
    assert [x.name for x in preloaded] == [
        "shared_publish",
        "sync_with_shared",
        "sync_with_shared_fast",
    ]


def test_mega_moe_deferred_shared_producer_modes(monkeypatch):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")

    seq: list[str] = []
    cur_stream = MagicMock()
    cur_stream.wait_stream.side_effect = lambda _s: seq.append("cur_wait_stream")
    cur_stream.wait_event.side_effect = lambda _e: seq.append("cur_wait_event")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: cur_stream)

    class DummyStream:
        pass

    monkeypatch.setattr(torch.cuda, "Stream", DummyStream)

    mega = object.__new__(mega_moe_mod.MegaMoEGfx1250)
    mega._config = SimpleNamespace(hidden_dim=16)
    mega._resolve_combine_quant = lambda _q: 0
    mega._check_inputs = lambda *_a, **_k: None
    mega._check_post_norm = lambda *_a, **_k: None
    mega._compute = lambda *_a, **_k: seq.append("compute") or "exp_out"

    ep = SimpleNamespace(
        _dispatch=object(),
        _combine=SimpleNamespace(
            validate_shared_add=lambda *_a: seq.append("validate_shared")
        ),
        supports_shared_ready_publish=True,
        waits_shared_ready_after_sync=True,
        dispatch=lambda *_a, **_k: seq.append("dispatch")
        or SimpleNamespace(routing=SimpleNamespace(token_count=192)),
        prepare=lambda *_a, **_k: SimpleNamespace(scatter=None, dispatch_context=None),
        ensure_combine_compiled=lambda _qb, has_sh, pub: seq.append(
            f"ensure:{has_sh}:{pub}"
        ),
        publish_shared_ready=lambda _s: seq.append("publish_shared_ready"),
        combine=lambda *_a, **kw: seq.append(
            f"combine:pub={kw.get('shared_ready_published')}:ev={kw.get('shared_ready') is not None}"
        )
        or "combined_out",
    )
    mega._ep = ep
    ep.dep4_profile = False
    assert mega.accepts_shared_producer is False
    ep.dep4_profile = True
    assert mega.accepts_shared_producer is True

    hs = torch.zeros((192, 16), dtype=torch.bfloat16)
    tw = torch.ones((192, 6), dtype=torch.float32)
    ti = torch.zeros((192, 6), dtype=torch.int32)
    w = torch.zeros((1,), dtype=torch.uint8)
    shared_tensor = torch.zeros((192, 16), dtype=torch.bfloat16)

    # 1) Event mode (EVENTLESS_SHARED=0): dispatch -> compute -> producer -> combine(ev=True)
    monkeypatch.setenv("AITER_MEGA_EVENTLESS_SHARED", "0")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ev_obj = object()
    out = mega.forward(
        hs,
        tw,
        ti,
        w1=w,
        w2=w,
        w1_scale=w,
        w2_scale=w,
        shared_add=lambda: (seq.append("producer") or shared_tensor, ev_obj),
    )
    assert out == "combined_out"
    assert seq == [
        "dispatch",
        "compute",
        "producer",
        "validate_shared",
        "ensure:True:False",
        "combine:pub=False:ev=True",
    ]

    # 2) Stream mode (EVENTLESS_SHARED=1): dispatch -> compute -> producer -> publish -> combine -> join
    seq.clear()
    monkeypatch.setenv("AITER_MEGA_EVENTLESS_SHARED", "1")
    side_st = DummyStream()
    out = mega.forward(
        hs,
        tw,
        ti,
        w1=w,
        w2=w,
        w1_scale=w,
        w2_scale=w,
        shared_add=lambda: (seq.append("producer") or shared_tensor, side_st),
    )
    assert out == "combined_out"
    assert seq == [
        "dispatch",
        "compute",
        "producer",
        "validate_shared",
        "ensure:True:True",
        "publish_shared_ready",
        "combine:pub=True:ev=False",
        "cur_wait_stream",
    ]

    # 3) shared_ready_published=True + callable producer MUST raise ValueError
    with pytest.raises(ValueError, match="deferred shared_add producer"):
        mega.forward(
            hs,
            tw,
            ti,
            w1=w,
            w2=w,
            w1_scale=w,
            w2_scale=w,
            shared_add=lambda: (shared_tensor, None),
            shared_ready_published=True,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
