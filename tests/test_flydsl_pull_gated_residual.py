# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gated-residual epilogue of the pull all-reduce: layout and ladder,
eligibility checks, preload and teardown, and the communicator entry points.
No GPU and no process group: tensors and launchers are stubs."""

import contextlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from flydsl.expr.typing import Stream

from aiter.dist.device_communicators import flydsl_backends as fb
from aiter.ops.flydsl import allreduce_policy as P
from aiter.ops.flydsl import pull_allreduce_rmsnorm as par
from aiter.ops.flydsl.kernels.comm import quick_allreduce_pull as K
from aiter.ops.flydsl.kernels.comm import (
    quick_allreduce_pull_gated_residual as KG,
)

H = KG.GATED_H
GEMMA = P.fused_pull_ladder(world_size=4, link="xgmi", arch="gfx950", hidden=par.HIDDEN)
GATED = P.fused_pull_ladder(world_size=4, link="xgmi", arch="gfx950", hidden=H)
WINDOW = P.Window(0, 12300 * 1024)
_TORCH_ZEROS = torch.zeros


def _needs_built_aiter():
    if getattr(sys.modules.get("aiter"), "__aiter_stub__", False):
        pytest.skip("needs a built AITER")


def _tensor(shape, dtype, *, device=0, contiguous=True, ptr=0):
    t = MagicMock(spec=torch.Tensor)
    t.shape = torch.Size(shape)
    t.dim.return_value = len(shape)
    t.dtype = dtype
    t.device = SimpleNamespace(index=device)
    t.is_contiguous.return_value = contiguous
    t.data_ptr.return_value = ptr
    return t


def _tensors(rows=4):
    return (
        _tensor((rows, H), torch.bfloat16, ptr=16),
        _tensor((rows, H), torch.float32, ptr=32),
        _tensor((H,), torch.float32, ptr=48),
        _tensor((H,), torch.float32, ptr=64),
        _tensor((H,), torch.bfloat16, ptr=80),
    )


def _engine(
    monkeypatch, *, capturing=True, stream_capturing=True, loaded=True, enabled=True
):
    eng = object.__new__(par.PullAllReduceRMSNorm)
    eng._ladders = {par.HIDDEN: GEMMA, par.GATED_HIDDEN: GATED}
    eng.window = WINDOW
    eng.max_rows = 1024
    eng._gated_max_rows = KG.GATED_MAX_ROWS
    eng.gated_residual_enabled = enabled
    eng._capturing = capturing
    eng._device_index = 0
    eng._inputs = []
    eng.rank = 0
    eng._launched = False
    eng._bufs = [10, 20, 30, 40]
    eng._counts = torch.zeros(3 * K.MAX_ROWS + KG.GATED_MAX_ROWS, dtype=torch.int32)
    eng._table = torch.zeros(1, par.WORLD, dtype=torch.int64)
    monkeypatch.setattr(
        par, "_gated_kernel", lambda device, rpw: SimpleNamespace(rpw=rpw)
    )
    monkeypatch.setattr(par, "launcher_loaded", lambda launch: loaded)
    monkeypatch.setattr(
        par.torch.cuda, "is_current_stream_capturing", lambda: stream_capturing
    )
    return eng


def test_layout_ladder_and_kernel_factory():
    assert KG.GATED_H == H == 8192 and KG.GATED_MAX_ROWS == 512
    assert KG.GATED_REGIONS * KG.GATED_NW == K.PART_SIZE
    assert KG.GATED_BYTES == KG.GATED_RED_ROWS_OFF + KG.GATED_MAX_Q * KG.GATED_ROWB
    assert KG.GATED_BYTES % 4096 == 0
    assert [r.cfg for r in GATED] == [("gated_residual", 1), ("gated_residual", 2)]
    assert [r.min_bytes for r in GATED] == [0, 193 * 16384]
    for rows, rpw in zip((1, 192, 193, 512), (1, 1, 2, 2)):
        assert P.select_rung(GATED, rows * 16384).rows_per_wg == rpw
    assert [P.pull_rung_max_rows(r) for r in GATED] == [192, 512]
    assert KG.gated_grid(1, 1) == 32 and KG.gated_grid(192, 1) == 192
    assert KG.gated_grid(193, 2) == 128 and KG.gated_grid(512, 2) == 256
    for bad in (-1, 0, 3):
        with pytest.raises(ValueError, match="1 or 2"):
            KG.make_gated_residual_pull_kernel(bad)
    for rpw in (1, 2):
        launch = KG.make_gated_residual_pull_kernel(rpw)
        assert (
            launch.kernel_name == f"allreduce_pull_ranks4_gated_residual_h8192_r{rpw}"
        )
        assert launch.compile_hints["waves_per_eu"] == KG.GATED_WAVES_PER_EU


@pytest.mark.parametrize("rows", [1, 192, 193, 512])
def test_rows_1_to_512_are_served_by_their_tier(monkeypatch, rows):
    eng = _engine(monkeypatch)
    assert eng.accepts_gated_residual(*_tensors(rows))
    assert eng.rung(rows, H).rows_per_wg == (1 if rows <= 192 else 2)
    assert eng.tier_name(rows, H) == f"gated_residual_{eng.rung(rows, H).rows_per_wg}"


def test_rows_outside_the_tiers_or_window_are_declined(monkeypatch):
    eng = _engine(monkeypatch)
    assert not eng.accepts_gated_residual(*_tensors(0))
    assert not eng.accepts_gated_residual(*_tensors(513))
    eng.window = P.Window(0, 4 * 16384)
    assert not eng.accepts_gated_residual(*_tensors(4))
    assert not _engine(monkeypatch, enabled=False).accepts_gated_residual(*_tensors())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: (_tensor((4, 6144), torch.bfloat16), *t[1:]),
        lambda t: (_tensor((4, H, 2), torch.bfloat16), *t[1:]),
        lambda t: (_tensor((4 * H,), torch.bfloat16), *t[1:]),
        lambda t: (t[0], _tensor((4, H - 1), torch.float32), *t[2:]),
        lambda t: (*t[:2], _tensor((H - 1,), torch.float32), *t[3:]),
        lambda t: (*t[:3], _tensor((H + 1,), torch.float32), t[4]),
        lambda t: (*t[:4], _tensor((H - 1,), torch.bfloat16)),
    ],
    ids=[
        "width",
        "rank",
        "row-rank",
        "residual-shape",
        "alpha-size",
        "beta-size",
        "w2-size",
    ],
)
def test_wrong_shapes_are_declined(monkeypatch, mutate):
    eng = _engine(monkeypatch)
    assert not eng.accepts_gated_residual(*mutate(_tensors()))


@pytest.mark.parametrize(
    "slot, dtype",
    [
        (0, torch.float32),
        (1, torch.bfloat16),
        (2, torch.bfloat16),
        (3, torch.bfloat16),
        (4, torch.float32),
    ],
    ids=["x", "residual", "alpha", "beta", "w2"],
)
def test_wrong_dtypes_are_declined(monkeypatch, slot, dtype):
    tensors = list(_tensors())
    tensors[slot] = _tensor(tuple(tensors[slot].shape), dtype)
    assert not _engine(monkeypatch).accepts_gated_residual(*tensors)


def test_bad_alignment_contiguity_device_and_capture_are_declined(monkeypatch):
    eng = _engine(monkeypatch)
    x, residual, alpha, beta, w2 = _tensors()
    assert not eng.accepts_gated_residual(
        _tensor((4, H), torch.bfloat16, contiguous=False), residual, alpha, beta, w2
    )
    assert not eng.accepts_gated_residual(
        x, _tensor((4, H), torch.float32, contiguous=False), alpha, beta, w2
    )
    assert not eng.accepts_gated_residual(
        _tensor((4, H), torch.bfloat16, ptr=2), residual, alpha, beta, w2
    )
    assert not eng.accepts_gated_residual(
        x, residual, alpha, beta, _tensor((H,), torch.bfloat16, ptr=8)
    )
    assert not eng.accepts_gated_residual(
        _tensor((4, H), torch.bfloat16, device=1), residual, alpha, beta, w2
    )
    assert not eng.accepts_gated_residual(None, None, None, None, None)
    assert not _engine(monkeypatch, capturing=False).accepts_gated_residual(*_tensors())
    # a call inside capture() but outside torch.cuda.graph (e.g. eager warmup)
    assert not _engine(monkeypatch, stream_capturing=False).accepts_gated_residual(
        *_tensors()
    )
    eng = _engine(monkeypatch)
    eng._inputs = [0] * par.MAX_ENTRIES
    assert not eng.accepts_gated_residual(*_tensors())
    assert not _engine(monkeypatch, loaded=False).accepts_gated_residual(*_tensors(8))


def test_gated_residual_launch_argument_order_and_stream(monkeypatch):
    eng = _engine(monkeypatch)
    monkeypatch.setattr(eng, "accepts_gated_residual", lambda *a: False)
    tensors = tuple(
        torch.zeros(*s, dtype=d)
        for s, d in (
            ((4, H), torch.bfloat16),
            ((4, H), torch.float32),
            ((H,), torch.float32),
            ((H,), torch.float32),
            ((H,), torch.bfloat16),
        )
    )
    with pytest.raises(ValueError, match="gated-residual"):
        eng.allreduce_gated_residual_rmsnorm(*tensors, 1e-6, 1e-5)
    eng.accepts_gated_residual = lambda *a: True
    calls = []
    monkeypatch.setattr(par, "check_launch_outside_capture", lambda l, *, owner: None)
    monkeypatch.setattr(par, "_run_compiled", lambda l, *a: calls.append((l, a)))
    monkeypatch.setattr(
        par.torch.cuda, "device", lambda i: contextlib.nullcontext(), raising=False
    )
    monkeypatch.setattr(par.torch.cuda, "current_stream", lambda i: None)
    out_res, out_norm = eng.allreduce_gated_residual_rmsnorm(*tensors, 1e-6, 1e-5)
    assert out_res.shape == (4, H) and out_res.dtype is torch.float32
    assert out_norm.shape == (4, H) and out_norm.dtype is torch.bfloat16
    launch, args = calls[-1]
    assert launch.rpw == 1 and len(args) == 17
    assert args[0].value == 4 and args[1].value == 0
    assert args[14].value == par._f32_bits(1e-6)
    assert args[15].value == par._f32_bits(1e-5)
    assert args[16].value is None and eng._launched
    assert eng._inputs and len(eng._inputs) == 1
    marker = Stream(7)
    eng.allreduce_gated_residual_rmsnorm(*tensors, 1e-6, 1e-5, stream=marker)
    assert calls[-1][1][-1] is marker


def _preload_engine(monkeypatch):
    eng = _engine(monkeypatch)
    eng._ladders = {par.GATED_HIDDEN: GATED}
    eng._preloaded = ()
    eng._gated_preloaded = ()
    eng._launched = False
    launches = {rpw: SimpleNamespace(rpw=rpw) for rpw in (1, 2)}
    monkeypatch.setattr(par, "_gated_kernel", lambda device, rpw: launches[rpw])
    built, grids = [], []
    monkeypatch.setattr(
        par, "load_launcher", lambda l, *a: built.append((l.rpw, a)) or Mock()
    )
    monkeypatch.setattr(
        par,
        "check_resident_grid",
        lambda l, c, *, grid, cu_count, owner: grids.append(
            (l.rpw, grid, cu_count, owner)
        ),
    )
    monkeypatch.setattr(
        par.torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setattr(
        par.torch.cuda, "device", lambda i: contextlib.nullcontext(), raising=False
    )
    monkeypatch.setattr(par.torch.cuda, "current_stream", lambda i: None)
    monkeypatch.setattr(par, "launcher_loaded", lambda launch: True)
    return eng, launches, built, grids


def test_gated_residual_preload_builds_both_kernels_and_checks_their_grids(monkeypatch):
    eng, launches, built, grids = _preload_engine(monkeypatch)
    eng.preload(par.GATED_HIDDEN)
    assert eng._gated_preloaded == (1, 193)
    assert [rpw for rpw, _ in built] == [1, 2]
    assert all(len(args) == 17 for _, args in built)
    assert grids == [
        (1, 192, 256, "PullAllReduceRMSNorm"),
        (2, 256, 256, "PullAllReduceRMSNorm"),
    ]
    assert all(not hasattr(l, "_cf") for l in launches.values())
    assert eng.gated_residual_loaded()


def test_a_failed_gated_residual_build_leaves_it_unloaded(monkeypatch):
    eng, _launches, built, _grids = _preload_engine(monkeypatch)
    monkeypatch.setattr(
        par, "check_resident_grid", Mock(side_effect=[None, RuntimeError("grid")])
    )
    eng.preload(par.GATED_HIDDEN)
    assert [rpw for rpw, _ in built] == [1, 2]
    assert eng._gated_preloaded == ()
    assert not eng.gated_residual_loaded()


def _fake_ctor(monkeypatch, *, gather=None, enable_gated_residual=False):
    allocs, closed, freed, registries = [], [], [], []

    class FakeRegistry:
        def __init__(self):
            registries.append(self)

        def close(self):
            registries.append("closed")

    handles = [b"h0", b"h1", b"h2", b"h3"] if gather is None else gather
    monkeypatch.setattr(par, "_validate_ipc_process_group", lambda *a, **k: None)
    monkeypatch.setattr(par, "require_arch", lambda *, owner: "gfx950")
    monkeypatch.setattr(par, "_cuda_index", lambda device, *, owner: 0)
    monkeypatch.setattr(par, "_IpcRegistry", FakeRegistry)
    monkeypatch.setattr(
        par.IpcHeap,
        "alloc_uncached",
        classmethod(lambda cls, size: allocs.append(size) or 111),
    )
    monkeypatch.setattr(
        par.IpcHeap, "get_mem_handle_bytes", classmethod(lambda cls, ptr: b"mine")
    )
    if isinstance(handles, Exception):
        monkeypatch.setattr(
            par.IpcHeap,
            "gather_object_list_via_broadcast",
            Mock(side_effect=handles),
        )
    else:
        monkeypatch.setattr(
            par.IpcHeap,
            "gather_object_list_via_broadcast",
            lambda group, shard: handles,
        )
    monkeypatch.setattr(
        par.IpcHeap,
        "open_mem_handle",
        lambda h: 200 + handles.index(h) if isinstance(h, bytes) else 0,
    )
    monkeypatch.setattr(
        par.IpcHeap,
        "close_mem_handle",
        classmethod(lambda cls, ptr: closed.append(ptr)),
    )
    monkeypatch.setattr(
        par.IpcHeap,
        "free_device_mem",
        classmethod(lambda cls, ptr: freed.append(ptr)),
    )
    monkeypatch.setattr(
        par.torch.cuda, "device", lambda i: contextlib.nullcontext(), raising=False
    )
    monkeypatch.setattr(par.torch.cuda, "synchronize", lambda *a: None, raising=False)
    monkeypatch.setattr(
        par.torch,
        "zeros",
        lambda *s, **k: _TORCH_ZEROS(s[0], dtype=k.get("dtype")),
    )
    monkeypatch.setattr(par.dist, "all_reduce", lambda *a, **k: None)
    kwargs = {
        "group": "g",
        "device": 0,
        "rank": 0,
        "world_size": 4,
        "window": WINDOW,
        "ladders": {par.HIDDEN: GEMMA, par.GATED_HIDDEN: GATED},
        "enable_gated_residual": enable_gated_residual,
    }
    return kwargs, allocs, closed, freed, registries


def test_pull_engine_constructor_opts_into_the_gated_residual_region_and_tears_down(
    monkeypatch,
):
    kwargs, allocs, closed, freed, _registries = _fake_ctor(monkeypatch)
    eng = par.PullAllReduceRMSNorm(**kwargs)
    assert allocs == [K.BUF_BYTES] and eng.buf_bytes == K.BUF_BYTES
    assert eng._counts.numel() == 3 * K.MAX_ROWS
    assert not eng.supports_hidden(H) and not eng.gated_residual_enabled
    assert eng._bufs == [111, 201, 202, 203]
    eng.close()
    eng.close()
    assert closed == [201, 202, 203] and freed == [111]
    kwargs, allocs, closed, freed, _registries = _fake_ctor(
        monkeypatch, enable_gated_residual=True
    )
    eng = par.PullAllReduceRMSNorm(**kwargs)
    assert allocs == [K.BUF_BYTES + KG.GATED_BYTES]
    assert eng.buf_bytes == K.BUF_BYTES + KG.GATED_BYTES
    assert eng._counts.numel() == 3 * K.MAX_ROWS + KG.GATED_MAX_ROWS
    assert eng.supports_hidden(H) and eng.gated_residual_enabled
    eng.close()


def test_constructor_failure_closes_allocated_resources(monkeypatch):
    kwargs, allocs, _closed, freed, _registries = _fake_ctor(
        monkeypatch, gather=RuntimeError("gather")
    )
    with pytest.raises(RuntimeError, match="gather"):
        par.PullAllReduceRMSNorm(**kwargs)
    assert allocs == [K.BUF_BYTES] and freed == [111]
    kwargs, allocs, _closed, freed, _registries = _fake_ctor(
        monkeypatch, gather=[b"mine", None, None, None]
    )
    with pytest.raises(RuntimeError, match="failed to allocate"):
        par.PullAllReduceRMSNorm(**kwargs)


def _fake_backend(monkeypatch, *, gated_loaded=True):
    events = []

    class FakeEngine:
        def __init__(self, **kw):
            self.kw = kw
            self._registered_engine = SimpleNamespace(
                mxfp8_enabled=True,
                mxfp8_loaded=lambda: True,
                gated_residual_enabled=kw["enable_gated_residual"],
                gated_residual_loaded=lambda: gated_loaded,
                accepts_gated_residual=lambda *a: True,
                allreduce_gated_residual_rmsnorm=lambda *a, stream=None: (
                    "out_residual",
                    "out_norm",
                    stream,
                ),
            )
            self.accepts_gated_residual = lambda *a: (
                self._registered_engine.gated_residual_enabled
                and self._registered_engine.accepts_gated_residual(*a)
            )
            self.allreduce_gated_residual_rmsnorm = (
                self._registered_engine.allreduce_gated_residual_rmsnorm
            )
            self.min_bytes = 0
            self.max_bytes = None
            events.append(("construct", kw))

        def supports_hidden(self, hidden):
            return hidden == par.HIDDEN or (
                hidden == H and self.kw["enable_gated_residual"]
            )

        def preload(self, hidden, *, mxfp8=False):
            events.append(("preload", hidden, mxfp8))

        def close(self):
            events.append("close")

    monkeypatch.setattr(fb, "_FLY_IMPORT_OK", True)
    monkeypatch.setattr(fb, "pull_enabled", lambda: True)
    monkeypatch.setattr(fb, "pull_mxfp8_enabled", lambda: False)
    monkeypatch.setattr(fb.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(fb.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(fb, "vote_on_digest", lambda *a, **k: True)
    monkeypatch.setattr(
        fb,
        "_pull_digest",
        lambda **kw: events.append(("digest", kw["gated_residual"])) or 1,
    )
    monkeypatch.setattr(fb, "all_ranks_agree", lambda ok, group: ok)
    monkeypatch.setattr(fb, "FlyQuickAllReduceRMSNorm", FakeEngine)
    monkeypatch.setattr(
        fb,
        "fly_policy",
        SimpleNamespace(
            SUPPORTED_WORLDS=(4,),
            SUPPORTED_ARCHS=("gfx950",),
            NoPolicyError=Exception,
            detect_link=lambda: "xgmi",
            resolve_fused_policy=lambda **kw: SimpleNamespace(
                pull_window=lambda: WINDOW
            ),
            fused_pull_hiddens=lambda **kw: (par.HIDDEN, H),
            fused_pull_ladder=lambda **kw: (object(),),
        ),
    )
    pkg = SimpleNamespace(get_gfx_runtime=lambda: "gfx950")
    for name in ("aiter.jit", "aiter.jit.utils"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", pkg)
    return events


def test_backend_builds_the_epilogue_at_construction_only_on_opt_in(monkeypatch):
    monkeypatch.delenv(fb.PULL_GATED_RESIDUAL_ENV, raising=False)
    events = _fake_backend(monkeypatch)
    backend = fb.FlyDSLPullAllReduceRMSNorm(group="g", device=torch.device("cpu"))
    assert not backend.disabled
    assert ("digest", False) in events
    assert ("preload", par.HIDDEN, False) in events
    assert ("preload", H, False) not in events
    assert not backend.should_fly_pull_gated_residual_rmsnorm(*_tensors())
    monkeypatch.setenv(fb.PULL_GATED_RESIDUAL_ENV, "1")
    events = _fake_backend(monkeypatch)
    backend = fb.FlyDSLPullAllReduceRMSNorm(group="g", device=torch.device("cpu"))
    assert not backend.disabled
    assert ("digest", True) in events
    assert [e for e in events if e[0] == "preload"] == [
        ("preload", par.HIDDEN, False),
        ("preload", H, False),
    ]
    assert backend._engine.kw["enable_gated_residual"] is True
    tensors = _tensors()
    assert backend.should_fly_pull_gated_residual_rmsnorm(*tensors)
    assert backend.fly_pull_gated_residual_rmsnorm(*tensors, 1e-6, 1e-5) == (
        "out_residual",
        "out_norm",
        None,
    )
    assert backend._engine._registered_engine.gated_residual_enabled is True
    backend.disabled = True
    assert not backend.should_fly_pull_gated_residual_rmsnorm(*tensors)
    _fake_backend(monkeypatch, gated_loaded=False)
    backend = fb.FlyDSLPullAllReduceRMSNorm(group="g", device=torch.device("cpu"))
    assert not backend.should_fly_pull_gated_residual_rmsnorm(*tensors)


@pytest.mark.parametrize("here, everywhere", [(True, True), (True, False)])
def test_every_rank_serves_gated_residual_only_where_all_built_it(
    monkeypatch, here, everywhere
):
    pull = SimpleNamespace(
        gated_residual_enabled=True, gated_residual_loaded=lambda: here
    )
    seen = []

    def agree(ok, group):
        seen.append(ok)
        return ok and everywhere

    monkeypatch.setattr(fb, "all_ranks_agree", agree)
    fb.agree_pull_gated_residual(SimpleNamespace(_registered_engine=pull), "g")
    assert seen == [here] and pull.gated_residual_enabled is everywhere


def test_custom_allreduce_exposes_the_gated_residual_entry_points():
    _needs_built_aiter()
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca._fly_pull = None
    tensors = _tensors()
    assert not ca.should_fly_pull_gated_residual_rmsnorm(*tensors)
    engine = SimpleNamespace(
        should_fly_pull_gated_residual_rmsnorm=Mock(return_value=True),
        fly_pull_gated_residual_rmsnorm=Mock(return_value=("out_residual", "out_norm")),
    )
    ca._fly_pull = engine
    assert ca.should_fly_pull_gated_residual_rmsnorm(*tensors)
    assert ca.fly_pull_gated_residual_rmsnorm(*tensors, 1e-6, 1e-5) == (
        "out_residual",
        "out_norm",
    )
    engine.should_fly_pull_gated_residual_rmsnorm.assert_called_once_with(*tensors)
    engine.fly_pull_gated_residual_rmsnorm.assert_called_once_with(
        *tensors, 1e-6, 1e-5, stream=None
    )


def test_bad_gated_rung_is_rejected():
    for kwargs, match in (
        ({"rows_per_wg": 3}, "rows_per_wg"),
        ({"rows_per_wg": 1, "hoist": False}, "hoist"),
    ):
        with pytest.raises(ValueError, match=match):
            P._check_pull_rung(
                P.FusedPullRung(min_bytes=0, kernel="gated_residual", **kwargs), "r"
            )
