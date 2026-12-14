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
