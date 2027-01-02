# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from aiter.dist.device_communicators import custom_all_reduce as car


@pytest.mark.parametrize(
    "gcn_arch_name, expected",
    [
        ("gfx908", True),
        ("gfx908:sramecc+:xnack-", True),
        ("gfx90a", False),
        ("gfx942", False),
        ("gfx950", False),
        ("gfx1250", False),
    ],
)
def test_detect_gfx908(gcn_arch_name, expected):
    fake_props = SimpleNamespace(gcnArchName=gcn_arch_name)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=fake_props),
    ):
        assert car._detect_gfx908(device=0) is expected


@pytest.mark.parametrize(
    "gcn_arch_name, expandable, env_raw, want_uncached, want_raw_cached",
    [
        ("gfx908", False, False, True, False),
        ("gfx908:sramecc+:xnack-", True, True, True, False),
        ("gfx942", False, False, False, False),
        ("gfx942", True, False, False, True),
        ("gfx950", False, True, False, True),
    ],
)
def test_init_ipc_input_pool_mode(
    gcn_arch_name, expandable, env_raw, want_uncached, want_raw_cached
):
    fake_pool = MagicMock()
    fake_pool.__getitem__.return_value = SimpleNamespace(data_ptr=1234)
    fake_pool.get_ipc_meta.return_value = ([], [])

    instance = car.CustomAllreduce.__new__(car.CustomAllreduce)
    instance.device = 0
    instance.group = object()
    instance._is_gfx1250 = False
    instance.rank_data = MagicMock(data_ptr=MagicMock(return_value=0), numel=lambda: 0)
    instance.fully_connected = True
    instance._meta_size = lambda: 4096
    instance._ops_init_custom_ar = MagicMock(return_value=1)
    instance._ops_register_input_buffer = MagicMock()
    instance._initLamport = MagicMock()

    fake_props = SimpleNamespace(gcnArchName=gcn_arch_name)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=fake_props),
        patch.object(car, "IPCBufferPool", return_value=fake_pool),
        patch.object(car, "_expandable_segments_enabled", return_value=expandable),
        patch.object(car, "env_flag", return_value=env_raw),
    ):
        instance._init_ipc(rank=0, world_size=2, max_size=1024 * 1024)

    input_calls = [c for c in fake_pool.create.call_args_list if c.args[0] == "input"]
    assert len(input_calls) == 1
    assert input_calls[0].kwargs["uncached"] is want_uncached
    assert input_calls[0].kwargs["raw_cached"] is want_raw_cached
