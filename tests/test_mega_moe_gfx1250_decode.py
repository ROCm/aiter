# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host ordering for the gfx1250 persistent kernel, without GPU launches."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from mori_stand_in import install_mori_stand_in

install_mori_stand_in()

from aiter.jit import core
from aiter.ops.flydsl import iod_locality, mega_iod_locality
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe, transport


def test_external_output_waits_before_persistent_launch(monkeypatch):
    calls = []
    event = object()
    stream = SimpleNamespace(wait_event=lambda e: calls.append(("wait", e)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    mega = object.__new__(mega_moe.MegaMoEGfx1250)
    mega._moev2 = lambda args: None
    mega._resolve_combine_quant = lambda wire: 0
    mega._check_inputs = mega._check_post_norm = lambda *args: None
    mega._situ_floats = lambda: (1.0, 1.0)
    shared = torch.ones(2, 5120, dtype=torch.bfloat16)

    def launch(*args, **kwargs):
        calls.append(("launch", kwargs["shared_add"] is shared))
        return shared

    mega._ep = SimpleNamespace(
        megakernel_for=lambda bound: SimpleNamespace(forward=launch),
        drop_pending_plan=lambda: calls.append("drop"),
    )
    result = mega.forward(
        shared,
        None,
        None,
        w1=None,
        w2=None,
        w1_scale=None,
        w2_scale=None,
        shared_add=shared,
        shared_ready=event,
    )
    assert result is shared
    assert calls == [("wait", event), "drop", ("launch", True)]


def test_mhc_cold_and_cached_ranks_take_same_barrier(monkeypatch):
    mhc = importlib.import_module("aiter.ops.mega_mhc")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    name = "module_mega_mhc_stream_h5120"

    def load(module):
        assert module == name
        calls.append("load")
        if "build" not in calls:
            raise ModuleNotFoundError(module)

    def build(module):
        assert module == name
        calls.append("build")

    monkeypatch.setattr(core, "get_module", load)
    monkeypatch.setattr(core, "build_ctypes_module", build)
    geo = SimpleNamespace(inter_dim=2304, experts=384, max_tokens_per_rank=1024)
    cfg = SimpleNamespace(geometry=geo, hidden_dim=5120, topk=6)
    comm = SimpleNamespace(barrier=lambda: calls.append("barrier"))
    warm = mhc._precompile_stream_h5120
    warm.cache_clear()
    try:
        transport._warm_dsv_mhc(cfg, comm)
        assert not calls
        geo.max_tokens_per_rank = 2048
        transport._warm_dsv_mhc(cfg, comm)
        transport._warm_dsv_mhc(cfg, comm)
        warm.cache_clear()  # another process, same prebuilt library
        transport._warm_dsv_mhc(cfg, comm)
        assert calls == [
            "load",
            "build",
            "load",
            "barrier",
            "barrier",
            "load",
            "barrier",
        ]
        cfg.hidden_dim = 7168
        transport._warm_dsv_mhc(cfg, comm)
        assert calls.count("barrier") == 3
    finally:
        warm.cache_clear()


@pytest.mark.parametrize("name", ["place_w13", "place_w2"])
def test_legacy_iod_loader_keeps_registries_separate(monkeypatch, name):
    calls = []
    weight, scale = torch.empty(1), torch.empty(1)
    place = getattr(iod_locality, name)
    monkeypatch.setattr(
        mega_iod_locality, name, lambda *args: calls.append(args) or True
    )
    monkeypatch.setattr(mega_iod_locality, "mode", lambda: 0)
    assert not place(weight, scale, 96)
    assert not calls
    monkeypatch.setattr(mega_iod_locality, "mode", lambda: 1)
    assert place(weight, scale, 96)
    assert calls == [(weight, scale, 96)]
    monkeypatch.setattr(iod_locality, "is_placed", lambda w: True)
    with pytest.raises(ValueError, match="grouped MoE"):
        place(weight, scale, 96)
    assert len(calls) == 1
