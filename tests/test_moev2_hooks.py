# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2 test hooks.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import pytest

from aiter.moev2 import hooks
from aiter.moev2.dispatch import tuned


def test_kernel_bench_callable_collects_and_restores():
    hooks.record_kernel("stage1", lambda: None)  # no collector: ignored
    with hooks.set_kernel_bench_callable() as calls:
        hooks.record_kernel("stage1", "k1")
        with hooks.set_kernel_bench_callable() as inner:
            hooks.record_kernel("stage2", "k2")
        hooks.record_kernel("stage2", "k3")
    assert calls == [("stage1", "k1"), ("stage2", "k3")]
    assert inner == [("stage2", "k2")]
    assert hooks._kernel_calls is None


def test_sort_impl_override_is_restored_on_error():
    with pytest.raises(RuntimeError), hooks.set_sort_impl("fake"):
        assert hooks.sort_impl("default") == "fake"
        raise RuntimeError
    assert hooks.sort_impl("default") == "default"


@pytest.mark.parametrize("outside", [None, "on", "a16w16"])
def test_legacy_only_deselects_v2_and_restores_the_selection(monkeypatch, outside):
    import os

    from aiter.moev2 import envs, paths

    if outside is None:
        monkeypatch.delenv(envs.AITER_MOEV2, raising=False)
    else:
        monkeypatch.setenv(envs.AITER_MOEV2, outside)
    envs.reload()
    try:
        selected = paths.active()
        assert selected or outside is None
        with pytest.raises(RuntimeError), hooks.legacy_only():
            assert envs.moev2_selection() == "off"
            assert paths.active() == () and not paths.any_active("op")
            raise RuntimeError
        assert os.environ.get(envs.AITER_MOEV2) == outside
        assert paths.active() == selected
    finally:
        monkeypatch.undo()
        envs.reload()


@pytest.mark.parametrize("module", ["aiter.fused_moe", "aiter.moev2.segments.sort"])
def test_a_rebound_sort_implementation_runs_on_the_legacy_sort(monkeypatch, module):
    """#9070: code written before the sort moved to aiter.moev2 rebinds
    `aiter.fused_moe._moe_sorting_impl`. Legacy's sort runs it, with one warning, also
    for a caller that imported `moe_sorting` from aiter.fused_moe; a rebinding in the
    sort module still runs, without a warning."""
    import importlib
    from types import SimpleNamespace

    import torch

    import aiter.fused_moe as fm
    from aiter.fused_moe import moe_sorting
    from aiter.moev2.segments import sort

    warnings, sorted_ids = [], []
    monkeypatch.setattr(sort, "_USE_CK_MOE_SORTING", False)
    monkeypatch.setattr(sort, "_USE_FLYDSL_MOE_SORTING", False)
    monkeypatch.setattr(fm, "logger", SimpleNamespace(warning=warnings.append))

    def unpatched_sort(*args, **kwargs):
        raise AssertionError("the rebound sort implementation did not run")

    monkeypatch.setattr(sort, "_moe_sorting_impl", unpatched_sort)
    monkeypatch.setattr(
        importlib.import_module(module),
        "_moe_sorting_impl",
        lambda topk_ids, *args, **kwargs: sorted_ids.append(topk_ids) or "sorted",
    )
    fm._warn_sort_impl_rebound.cache_clear()
    try:
        topk_ids = torch.zeros((3, 2), dtype=torch.int32)
        for sort_call in (fm.moe_sorting, moe_sorting):
            assert sort_call(topk_ids, torch.ones((3, 2)), 8, 128, torch.bfloat16) == (
                "sorted"
            )
        assert len(sorted_ids) == 2 and all(t is topk_ids for t in sorted_ids)
        assert len(warnings) == (module == "aiter.fused_moe")
    finally:
        fm._warn_sort_impl_rebound.cache_clear()


def test_a_rebound_sort_implementation_is_not_run_by_a_v2_whole_graph_call(
    monkeypatch,
):
    """#9070: v2's whole-graph segment runs backends that legacy also calls, and the
    gfx942 FlyDSL segments run the gfx942 FlyDSL backend's stages, which sort through
    `aiter.fused_moe.moe_sorting`. A rebinding of `aiter.fused_moe._moe_sorting_impl`
    takes effect on the legacy call only."""
    from types import SimpleNamespace

    import torch

    import aiter.fused_moe as fm
    from aiter.fused_moe import moe_sorting
    from aiter.moev2.segments import flydsl_gfx942, sort
    from aiter.moev2.segments.full_impl import FullImpl

    warnings, ran = [], []
    monkeypatch.setattr(sort, "_USE_CK_MOE_SORTING", False)
    monkeypatch.setattr(sort, "_USE_FLYDSL_MOE_SORTING", False)
    monkeypatch.setattr(fm, "logger", SimpleNamespace(warning=warnings.append))
    monkeypatch.setattr(
        sort, "_moe_sorting_impl", lambda *args, **kwargs: ran.append("sort")
    )
    monkeypatch.setattr(
        fm, "_moe_sorting_impl", lambda *args, **kwargs: ran.append("rebound")
    )
    topk_ids = torch.zeros((3, 2), dtype=torch.int32)
    topk_weights = torch.ones((3, 2))
    out = torch.empty((3, 128), dtype=torch.bfloat16)

    def backend_impl(request):
        moe_sorting(request.topk_ids, request.topk_weight, 8, 128, torch.bfloat16)
        return out

    class Call(dict):
        activation = quant_type = gate_mode = None
        dtype = torch.bfloat16

        def __missing__(self, key):
            return None

    call = Call(
        hidden_states=out, w1=out, w2=out, topk_weight=topk_weights, topk_ids=topk_ids
    )
    metadata = SimpleNamespace(full_impl=backend_impl, ksplit=0)
    run = SimpleNamespace(
        c=call,
        metadata=metadata,
        token_num=topk_ids.shape[0],
        block_size_M=None,
        q_dtype_a=None,
        values={},
    )
    fm._warn_sort_impl_rebound.cache_clear()
    try:
        FullImpl().execute(run, None)
        assert run.values["out"] is out
        assert (ran, warnings) == (["sort"], [])
        run.held = []
        flydsl_gfx942._launch(run, "sort", backend_impl, SimpleNamespace(**call))
        assert (ran, warnings) == (["sort", "sort"], [])
        moe_sorting(topk_ids, topk_weights, 8, 128, torch.bfloat16)
        assert ran == ["sort", "sort", "rebound"] and len(warnings) == 1
    finally:
        fm._warn_sort_impl_rebound.cache_clear()


def test_the_a16w4_routing_sort_does_not_take_over_a_pending_addend(monkeypatch):
    """#9070: `flydsl_a16w4_moe` sorts for routing only (it clears its own `out` and
    discards the sort's moe_buf), so a rebound `_moe_sorting_impl` must get
    `accumulate=False` and never mark a pending addend consumed."""
    pytest.importorskip("flydsl")
    from types import SimpleNamespace

    import torch

    import aiter.fused_moe as fm
    from aiter.jit.utils import chip_info
    from aiter.moev2.segments import sort
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a16w4_moe
    from aiter.ops.flydsl.moe_a16w4_policy import A16W4Tiles

    class Sorted(Exception):
        pass

    calls = []

    def rebound(*args, **kwargs):
        calls.append(kwargs)
        raise Sorted

    monkeypatch.setattr(sort, "_USE_CK_MOE_SORTING", False)
    monkeypatch.setattr(sort, "_USE_FLYDSL_MOE_SORTING", False)
    monkeypatch.setattr(fm, "logger", SimpleNamespace(warning=lambda *a: None))
    monkeypatch.setattr(fm, "_moe_sorting_impl", rebound)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    experts, model_dim, inter_dim = 2, 256, 128
    u8 = torch.uint8
    fm._warn_sort_impl_rebound.cache_clear()
    try:
        with pytest.raises(Sorted):
            flydsl_a16w4_moe(
                hidden_states=torch.zeros(3, model_dim, dtype=torch.bfloat16),
                w1=torch.zeros(experts, 2 * inter_dim, model_dim // 2, dtype=u8),
                w2=torch.zeros(experts, model_dim, inter_dim // 2, dtype=u8),
                w1_scale=torch.zeros(experts * 2 * inter_dim * 8, dtype=u8),
                w2_scale=torch.zeros(experts * model_dim * 8, dtype=u8),
                topk_ids=torch.zeros(3, 1, dtype=torch.int32),
                topk_weights=torch.ones(3, 1, dtype=torch.float32),
                swiglu_limit=7.0,
                tiles=A16W4Tiles(32, 128, 256, 256, 128),
            )
    finally:
        fm._warn_sort_impl_rebound.cache_clear()
    assert len(calls) == 1 and calls[0]["accumulate"] is False


def test_clear_cache_clears_registered_caches():
    calls = []

    @tuned.cached
    def lookup(key):
        calls.append(key)
        return key

    try:
        lookup(1)
        lookup(1)
        tuned.clear_cache()
        lookup(1)
        assert calls == [1, 1]
    finally:
        tuned._CACHES.remove(lookup)


def test_clear_cache_recomputes_the_default_parameters(monkeypatch):
    from aiter.moev2.segments import defaults

    try:
        monkeypatch.setenv("AITER_USE_NT", "0")
        monkeypatch.setenv("AITER_KSPLIT", "2")
        monkeypatch.setattr(defaults, "get_cu_num", lambda: 80)
        tuned.clear_cache()
        before = (
            defaults.use_nt(1, 8, 256),
            defaults.get_ksplit(1, 8, 256, 512, 7168),
            defaults.get_block_size_M(256, 8, 8, 512),
        )
        monkeypatch.setenv("AITER_USE_NT", "1")
        monkeypatch.setenv("AITER_KSPLIT", "4")
        monkeypatch.setattr(defaults, "get_cu_num", lambda: 304)
        tuned.clear_cache()
        after = (
            defaults.use_nt(1, 8, 256),
            defaults.get_ksplit(1, 8, 256, 512, 7168),
            defaults.get_block_size_M(256, 8, 8, 512),
        )
        assert before[:2] == (False, 2) and after[:2] == (True, 4)
        assert (before[2], after[2]) == (128, 32)
    finally:
        monkeypatch.undo()
        tuned.clear_cache()
