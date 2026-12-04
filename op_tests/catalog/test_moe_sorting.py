# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools

import pytest
import torch

import aiter.moev2.segments.sort as sort_module
from aiter.catalog.ops.moe_sorting.api import moe_sorting_op
from aiter.catalog.ops.moe_sorting.tests import (
    MoeSorting_Case,
    compare_outputs,
    moe_sorting_tests,
)
from aiter.catalog.registry import DeviceInfo
from aiter.ops.moe_sorting_opus import moe_sorting_opus_get_workspace_size

DEVICE = DeviceInfo.current()

TestMoeSorting = moe_sorting_tests.to_pytest_class(DEVICE)


# The OPUS host rules that choose the one-shot or the multi-phase sort, which
# the workspace size reveals: 0 means one-shot.


def _device_arch(device_id: int) -> str:
    props = torch.cuda.get_device_properties(device_id)
    return str(getattr(props, "gcnArchName", props.name)).split(":", 1)[0]


def test_opus_auto_dispatch_boundaries():
    device_id = torch.cuda.current_device()
    if DEVICE.arch != "gfx950":
        for experts, expected_multi in ((384, False), (385, False), (512, True)):
            size = moe_sorting_opus_get_workspace_size(1, experts, 8, 0, device_id)
            assert (size > 0) == expected_multi, experts
        return

    tokens = (1, 7, 8, 12, 16, 17, 24, 25, 31)
    multi_from = {
        127: (),
        128: (17, 24, 25, 31),
        192: (17, 24, 25, 31),
        255: (17, 24, 25, 31),
        256: (8, 12, 16, 17, 24, 25, 31),
        257: (8, 12, 16, 17, 24, 25, 31),
        383: (8, 12, 16, 17, 24, 25, 31),
        384: tokens,
        385: tokens,
    }
    for experts, m in itertools.product(multi_from, tokens):
        auto, oneshot, multi = (
            moe_sorting_opus_get_workspace_size(m, experts, 8, policy, device_id)
            for policy in (0, 1, 2)
        )
        assert (auto > 0) == (m in multi_from[experts]), (experts, m)
        assert oneshot == 0 and multi > 0, (experts, m)


def test_opus_workspace_uses_explicit_device():
    original = torch.cuda.current_device()
    target = (original + 1) % torch.cuda.device_count()
    try:
        workspace = moe_sorting_opus_get_workspace_size(8, 256, 8, 0, target)
        assert torch.cuda.current_device() == original
        if _device_arch(target) == "gfx950":
            assert workspace > 0
    finally:
        torch.cuda.set_device(original)


def test_opus_workspace_follows_the_device_arch():
    arches = [_device_arch(i) for i in range(torch.cuda.device_count())]
    gfx950 = next((i for i, arch in enumerate(arches) if arch == "gfx950"), None)
    other = next((i for i, arch in enumerate(arches) if arch != "gfx950"), None)
    if gfx950 is None or other is None:
        pytest.skip("needs a gfx950 and a non-gfx950 device")

    original = torch.cuda.current_device()
    try:
        torch.cuda.set_device(other)
        assert moe_sorting_opus_get_workspace_size(1, 385, 8, 0, gfx950) > 0
        torch.cuda.set_device(gfx950)
        assert moe_sorting_opus_get_workspace_size(1, 385, 8, 0, other) == 0
    finally:
        torch.cuda.set_device(original)


# The one-workgroup sort: every shape tier it compiles, beyond the shared cases.

ONEWG = moe_sorting_op.get_kernel("moe_sorting_onewg")
ONEWG_CASES = [
    MoeSorting_Case(m, 128, topk, bs, accumulate=False, unordered=True, routing=routing)
    for topk, bs, m, routing in itertools.product(
        (4, 8),
        (16, 32, 64),
        (1, 2, 8, 16, 17, 24, 32, 48, 64, 96, 128, 192, 256, 384, 448, 512),
        ("random", "skewed", "one_expert_set"),
    )
]
# Sorted-row bounds that fill whole 16-byte tiles, which once failed to compile.
ONEWG_TILE_BOUNDARY_CASES = [
    MoeSorting_Case(m, 128, topk, bs, accumulate=False, unordered=True)
    for topk, bs, m in (
        (1, 16, 1),
        (1, 32, 64),
        (1, 64, 100),
        (2, 16, 1),
        (2, 32, 33),
        (3, 16, 300),
        (6, 16, 150),
    )
]


@pytest.mark.parametrize("case", ONEWG_CASES + ONEWG_TILE_BOUNDARY_CASES, ids=str)
def test_onewg_shape_tiers(case: MoeSorting_Case):
    op_input = case.make_input(seed=0, device="cuda")
    shape = moe_sorting_op.input_to_shape(op_input)
    instances = list(ONEWG.available_instances(shape, DEVICE))
    if case in ONEWG_TILE_BOUNDARY_CASES and DEVICE.arch == "gfx950":
        assert instances, f"{case} is not served by the one-workgroup sort"
    if not instances:
        pytest.skip(f"no one-workgroup instance for {shape}")
    expected = moe_sorting_op.reference(op_input)
    for instance in instances:
        compare_outputs(case, op_input, ONEWG.run(op_input, instance), expected)


def test_unordered_calls_take_the_one_workgroup_sort(monkeypatch):
    case = MoeSorting_Case(48, 128, 4, accumulate=False, unordered=True)
    op_input = case.make_input(seed=0, device="cuda")
    if not list(
        ONEWG.available_instances(moe_sorting_op.input_to_shape(op_input), DEVICE)
    ):
        pytest.skip("no one-workgroup instance on this device")

    results = []
    take_onewg = sort_module._flydsl_moe_sorting_onewg

    def recording(*args, **kwargs):
        results.append(take_onewg(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(sort_module, "_flydsl_moe_sorting_onewg", recording)
    out = moe_sorting_op.run(op_input)
    assert results and results[0] is not None, "the one-workgroup sort was not taken"
    assert all(a is b for a, b in zip(out[:4], results[0]))
