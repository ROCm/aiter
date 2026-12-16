# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests of get_partition_info, with fake torch device properties."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import chip_info

# Two GPUs: 0000:0c:00.0 and 0000:22:00.0.
BUSES = (0x0C, 0x22)


@pytest.fixture
def gpus(monkeypatch, tmp_path):
    """Fake GPUs. Set GPU i with gpus(i, gfx, cu, mode, xccs)."""
    props = {}
    monkeypatch.delenv("CU_NUM", raising=False)
    monkeypatch.delenv("AITER_FULL_CHIP_CU_NUM", raising=False)
    monkeypatch.setattr(chip_info, "_SYSFS_PCI_DEVICES", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(props))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: props[device]
    )
    chip_info.get_cu_num_device.cache_clear()

    def add(device, gfx, cu, mode=None, xccs=8):
        bus = BUSES[device]
        props[device] = SimpleNamespace(
            gcnArchName=f"{gfx}:sramecc+:xnack-",
            multi_processor_count=cu,
            pci_domain_id=0,
            pci_bus_id=bus,
            pci_device_id=0,
        )
        pci = tmp_path / f"0000:{bus:02x}:00.0"
        for xcc in range(xccs):
            (pci / "ip_discovery" / "die" / "0" / "GC" / str(xcc)).mkdir(parents=True)
        if mode is not None:
            (pci / "current_compute_partition").write_text(f"{mode}\n")

    yield add
    chip_info.get_cu_num_device.cache_clear()


@pytest.mark.parametrize(
    "gfx, cu, mode, want",
    [
        ("gfx942", 304, "SPX", (304, "SPX", 1)),
        ("gfx942", 152, "DPX", (304, "DPX", 2)),
        ("gfx942", 38, "CPX", (304, "CPX", 8)),
        ("gfx950", 64, "QPX", (256, "QPX", 4)),
        ("gfx942", 304, None, (None, None, None)),
    ],
)
def test_partition_from_sysfs(gpus, gfx, cu, mode, want):
    gpus(0, gfx, cu, mode)
    info = chip_info.get_partition_info(0)
    assert info.gfx == gfx and info.cu_num == cu
    assert (info.full_chip_cu_num, info.compute_partition, info.num_partitions) == want


def test_default_device_is_the_current_device(gpus):
    gpus(0, "gfx942", 304, "SPX")
    gpus(1, "gfx942", 152, "DPX")
    assert chip_info.get_partition_info() == chip_info.get_partition_info(1)
    assert chip_info.get_partition_info().compute_partition == "DPX"


@pytest.mark.parametrize(
    "env, mode, want",
    [
        ("256", None, (256, None, 2)),
        ("128", None, (128, None, 1)),
        ("200", None, (None, None, None)),
        ("64", None, (None, None, None)),
        ("512", "SPX", (128, "SPX", 1)),
    ],
)
def test_full_chip_env(gpus, monkeypatch, env, mode, want):
    """An SR-IOV VF guest has no current_compute_partition."""
    monkeypatch.setenv("AITER_FULL_CHIP_CU_NUM", env)
    gpus(0, "gfx950", 128, mode)
    info = chip_info.get_partition_info(0)
    assert (info.full_chip_cu_num, info.compute_partition, info.num_partitions) == want


def test_cu_num_env_lowers_only_cu_num(gpus, monkeypatch):
    monkeypatch.setenv("CU_NUM", "80")
    gpus(0, "gfx942", 152, "DPX")
    info = chip_info.get_partition_info(0)
    assert (info.cu_num, info.full_chip_cu_num, info.num_partitions) == (80, 304, 2)


@pytest.fixture
def tuned(gpus, monkeypatch):
    """gpus, with the tuned CU caches cleared."""
    monkeypatch.delenv("AITER_TUNED_CU_FALLBACK", raising=False)
    monkeypatch.delenv("GPU_ARCHS", raising=False)
    chip_info._tuned_cu_nums_of_device.cache_clear()
    chip_info._shared_tuned_cu_nums.cache_clear()
    yield gpus
    chip_info._tuned_cu_nums_of_device.cache_clear()
    chip_info._shared_tuned_cu_nums.cache_clear()


@pytest.mark.parametrize(
    "gfx, cu, mode, full_env, cu_nums",
    [
        ("gfx942", 152, "DPX", None, (152, 304)),
        ("gfx942", 38, "CPX", None, (38, 304)),
        ("gfx950", 128, "DPX", None, (128, 256)),
        ("gfx950", 128, None, "256", (128, 256)),  # SR-IOV VF guest
        ("gfx950", 128, None, None, (128,)),
        ("gfx942", 304, "SPX", None, (304,)),
        ("gfx942", 80, "SPX", None, (80,)),  # MI308X
        ("gfx942", 228, "SPX", None, (228,)),  # MI300A
        ("gfx90a", 104, None, None, (104,)),
    ],
)
def test_only_partitions_use_full_chip_rows(
    tuned, monkeypatch, gfx, cu, mode, full_env, cu_nums
):
    """A partition falls back to the rows of its full chip; other GPUs match exactly."""
    if full_env:
        monkeypatch.setenv("AITER_FULL_CHIP_CU_NUM", full_env)
    tuned(0, gfx, cu, mode)
    tuned(1, gfx, cu, mode)
    assert chip_info.get_tuned_cu_nums() == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0]) == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0] + 1) == (cu_nums[0] + 1,)


def test_fallback_env_off_keeps_the_exact_cu_count(tuned, monkeypatch):
    monkeypatch.setenv("AITER_TUNED_CU_FALLBACK", "0")
    tuned(0, "gfx942", 152, "DPX")
    assert chip_info.get_tuned_cu_nums() == (152,)
    assert chip_info.get_tuned_cu_nums(152, device=0) == (152,)


def test_each_device_uses_its_own_partition(tuned, monkeypatch):
    tuned(0, "gfx942", 304, "SPX")
    tuned(1, "gfx942", 152, "DPX")
    assert chip_info.get_tuned_cu_nums(device=0) == (304,)
    assert chip_info.get_tuned_cu_nums(152, device=1) == (152, 304)
    assert chip_info.get_tuned_cu_nums(152, device=0) == (152,)
    assert chip_info.get_tuned_cu_nums(152) == (152, 304)  # current device 1
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert chip_info.get_tuned_cu_nums(304) == (304,)


def test_same_gpus_need_no_device_query(tuned, monkeypatch):
    """Tuned lookups run per call; on a node of one GPU kind they query no device."""
    tuned(0, "gfx942", 152, "DPX")
    tuned(1, "gfx942", 152, "DPX")
    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: calls.append(0) or 0)
    for _ in range(3):
        assert chip_info.get_tuned_cu_nums(152) == (152, 304)
    assert calls == []


def test_no_gpu_uses_exact_rows(tuned, monkeypatch):
    """An AOT dry run has no GPU and must not reach torch.cuda.current_device."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("init"))
    assert chip_info.get_tuned_cu_nums(152) == (152,)


@pytest.mark.parametrize(
    "gfx, cu, mode, cu_num, cu_nums",
    [
        ("gfx942", 304, "SPX", "152", (152,)),
        ("gfx950", 128, "DPX", "80", (80,)),
        ("gfx942", 152, "DPX", "80", (80,)),
        ("gfx950", 128, "DPX", "128", (128, 256)),
    ],
)
def test_cu_mask_emulation_is_not_a_partition(
    tuned, monkeypatch, gfx, cu, mode, cu_num, cu_nums
):
    """A CU_NUM other than the CU count of the partition uses only its own rows."""
    monkeypatch.setenv("CU_NUM", cu_num)
    tuned(0, gfx, cu, mode)
    tuned(1, gfx, cu, mode)
    assert chip_info.get_tuned_cu_nums(cu_nums[0]) == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0], device=1) == cu_nums


def test_partition_builds_full_chip_rows(tuned, monkeypatch):
    tuned(0, "gfx942", 152, "DPX")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 152)
    assert chip_info.get_build_targets() == [("gfx942", 152), ("gfx942", 304)]


def test_find_tuned_cu_row_prefers_the_own_cu_count(tuned):
    tuned(0, "gfx942", 152, "DPX")
    table = {
        ("gfx942", 152, 1): "own",
        ("gfx942", 304, 1): "full",
        ("gfx942", 304, 2): "full",
    }
    key = lambda shape: lambda cu: ("gfx942", cu, shape)
    assert chip_info.find_tuned_cu_row(table, key(1), "gfx942", 152, "t") == "own"
    assert chip_info.find_tuned_cu_row(table, key(2), "gfx942", 152, "t") == "full"
    assert chip_info.find_tuned_cu_row(table, key(3), "gfx942", 152, "t") is None
    assert chip_info.find_tuned_cu_row(table, key(2), "gfx942", 80, "t") is None
