# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests of get_partition_info: with a fake KFD topology and sysfs, and on the
GPUs of this node against HIP."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import chip_info

GFX_TARGET_VERSIONS = {
    "gfx942": 90402,
    "gfx950": 90500,
    "gfx90a": 90010,
    "gfx1250": 120500,
}


@pytest.fixture
def gpus(monkeypatch, tmp_path):
    """Fake KFD nodes. Add the next node with gpus(gfx, cu, mode, ...).

    torch has not started HIP, and a torch query that starts HIP fails.
    """
    for name in (
        "CU_NUM",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    for name in ("device_count", "current_device", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, lambda *_: pytest.fail("HIP"))
    monkeypatch.setattr(
        chip_info, "_rocminfo_gpu_agents", lambda: pytest.fail("rocminfo")
    )
    kfd, dri, pci = tmp_path / "kfd", tmp_path / "dri", tmp_path / "pci"
    monkeypatch.setattr(chip_info, "_KFD_TOPOLOGY_NODES", str(kfd))
    monkeypatch.setattr(chip_info, "_DEV_DRI", str(dri))
    monkeypatch.setattr(chip_info, "_SYSFS_PCI_DEVICES", str(pci))
    (kfd / "0").mkdir(parents=True)
    (kfd / "0" / "properties").write_text("cpu_cores_count 64\nsimd_count 0\n")
    dri.mkdir()
    hidden = set()

    def kfd_open(path, *args, **kwargs):
        """KFD fails a read of the node of a GPU outside the device cgroup."""
        if str(path) in hidden:
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), path)
        return open(path, *args, **kwargs)

    monkeypatch.setattr(chip_info, "open", kfd_open, raising=False)

    def add(
        gfx,
        cu,
        mode=None,
        bus=None,
        partition=0,
        kfd_readable=True,
        render=True,
        asic_revision=0,
        domain=0,
        device=0,
        harvested=0,
    ):
        node = len(list(kfd.iterdir()))
        bus = 0x0B + node if bus is None else bus
        props = {
            "simd_count": cu * 4,
            "simd_per_cu": 4,
            "gfx_target_version": GFX_TARGET_VERSIONS[gfx],
            "location_id": bus << 8 | device << 3 | partition,
            "domain": domain,
            "drm_render_minor": 127 + node,
            "unique_id": node * 0x1111111111111111,
            "capability": asic_revision << 22,
        }
        properties = kfd / str(node) / "properties"
        properties.parent.mkdir()
        properties.write_text("".join(f"{k} {v}\n" for k, v in props.items()))
        if not kfd_readable:
            hidden.add(str(properties))
        if render:
            (dri / f"renderD{props['drm_render_minor']}").touch()
        gpu = pci / f"{domain:04x}:{bus:02x}:{device:02x}.0"
        for xcc in range(8):
            gc = gpu / "ip_discovery" / "die" / "0" / "GC" / str(xcc)
            gc.mkdir(parents=True, exist_ok=True)
            (gc / "harvest").write_text(f"0x{int(xcc >= 8 - harvested)}\n")
        if mode is not None:
            (gpu / "current_compute_partition").write_text(f"{mode}\n")

    yield add


@pytest.mark.parametrize(
    "gfx, cu, mode, pci, want",
    [
        ("gfx942", 304, "SPX", {}, (304, "SPX", 1)),
        ("gfx942", 152, "DPX", {"domain": 0xA, "device": 2}, (304, "DPX", 2)),
        ("gfx942", 76, "TPX", {}, (228, "TPX", 3)),
        ("gfx950", 64, "QPX", {}, (256, "QPX", 4)),
        ("gfx942", 38, "CPX", {}, (304, "CPX", 8)),
        ("gfx950", 32, "CPX", {"harvested": 4}, (128, "CPX", 4)),
        ("gfx90a", 104, None, {}, (None, None, None)),
    ],
)
def test_partition_from_sysfs(gpus, gfx, cu, mode, pci, want):
    gpus(gfx, cu, mode, **pci)
    info = chip_info.get_partition_info(0)
    assert info.gfx == gfx and info.cu_num == cu
    assert (info.full_chip_cu_num, info.compute_partition, info.num_partitions) == want


def test_secondary_partition_reads_its_gpu(gpus):
    """A container that gets only partition 1 of a DPX GPU reads the GPU's mode."""
    gpus("gfx950", 128, "DPX", bus=0x83, kfd_readable=False)
    gpus("gfx950", 128, bus=0x83, partition=1)
    info = chip_info.get_partition_info(0)
    assert info == ("gfx950", 128, 256, "DPX", 2)


@pytest.mark.parametrize(
    "env, cu_nums",
    [
        ({}, [304, 152, 38]),
        ({"ROCR_VISIBLE_DEVICES": "2,0"}, [38, 304]),
        ({"ROCR_VISIBLE_DEVICES": "1,x,0"}, [152]),
        ({"ROCR_VISIBLE_DEVICES": "0,0,2"}, [304]),
        ({"ROCR_VISIBLE_DEVICES": "gpu-3"}, [152]),
        ({"ROCR_VISIBLE_DEVICES": "GPU-"}, []),
        ({"ROCR_VISIBLE_DEVICES": "2,0", "HIP_VISIBLE_DEVICES": "1"}, [304]),
        ({"HIP_VISIBLE_DEVICES": "2,2,0"}, [38, 304]),
        ({"HIP_VISIBLE_DEVICES": "GPU-bbbbbbbbbbbbbbbb,01"}, [38]),
        ({"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "0"}, []),
        ({"CUDA_VISIBLE_DEVICES": "1"}, [152]),
    ],
)
def test_device_order_of_hip(gpus, monkeypatch, env, cu_nums):
    """HIP numbers the GPUs that KFD, the render nodes, ROCr and HIP leave."""
    gpus("gfx942", 304, "SPX")
    gpus("gfx942", 76, "QPX", kfd_readable=False)
    gpus("gfx942", 152, "DPX")
    gpus("gfx942", 304, "SPX", render=False)
    for _ in range(6):  # nodes 5 to 10, so that node 11 comes after node 3
        gpus("gfx942", 76, "QPX", kfd_readable=False)
    gpus("gfx942", 38, "CPX")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    found = [chip_info.get_partition_info(d).cu_num for d in range(len(cu_nums))]
    assert found == cu_nums
    with pytest.raises(RuntimeError, match="not visible"):
        chip_info.get_partition_info(len(cu_nums))


@pytest.mark.parametrize(
    "asic_revision, agents, gfx",
    [
        (0, [("gfx1250-strict", 0)], "gfx1250-strict"),
        (0, [("gfx1250", 0)], "gfx1250"),
        (0, OSError("no rocminfo"), "gfx1250"),
        (1, [("gfx1250-strict", 0), ("gfx1250", 1)], "gfx1250"),
    ],
)
def test_a0_gfx1250_has_the_name_rocr_gives_it(
    gpus, monkeypatch, asic_revision, agents, gfx
):
    """ROCr names an A0 gfx1250 gfx1250-strict or gfx1250, by its version."""

    def rocminfo():
        if isinstance(agents, Exception):
            raise agents
        return agents

    monkeypatch.setattr(chip_info, "_rocminfo_gpu_agents", rocminfo)
    gpus("gfx1250", 256, asic_revision=asic_revision)
    assert chip_info.get_partition_info(0).gfx == gfx


def test_default_device_is_the_current_device(gpus, monkeypatch):
    """The default is device 0 until torch starts HIP, then torch's device."""
    gpus("gfx942", 304, "SPX")
    gpus("gfx942", 152, "DPX")
    assert chip_info.get_partition_info().cu_num == 304
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert chip_info.get_partition_info().cu_num == 152


@pytest.mark.parametrize("cu_num_env, cu_num", [("80", 80), ("400", 152)])
def test_cu_num_env_lowers_only_cu_num(gpus, monkeypatch, cu_num_env, cu_num):
    monkeypatch.setenv("CU_NUM", cu_num_env)
    gpus("gfx942", 152, "DPX")
    info = chip_info.get_partition_info(0)
    assert (info.cu_num, info.full_chip_cu_num, info.num_partitions) == (cu_num, 304, 2)


_PROBE = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import chip_info
kfd = []
for d, gpu in enumerate(chip_info._hip_gpus()):
    info = chip_info.get_partition_info(d)
    bus = int(gpu["location_id"]) >> 8 & 0xFF
    kfd.append([info.gfx, info.cu_num, int(gpu.get("domain", 0)), bus])
if kfd:  # the default device, which must not start HIP either
    chip_info.get_partition_info()
fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
kfd_open = "/dev/kfd" in fds
import torch
hip = []
for d in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(d)
    cu = chip_info.torch_processor_count_to_cu(p.gcnArchName, p.multi_processor_count)
    hip.append([p.gcnArchName.split(":")[0], cu, p.pci_domain_id, p.pci_bus_id])
print(json.dumps([kfd_open, kfd, hip]))
"""


@pytest.mark.skipif(not os.path.exists("/dev/kfd"), reason="needs an AMD GPU")
@pytest.mark.parametrize("reverse", [False, True])
def test_gpus_of_this_node_match_hip(reverse):
    """HIP device d is the GPU that get_partition_info(d) describes, and the
    process does not open /dev/kfd for it."""
    env = {k: v for k, v in os.environ.items() if k != "CU_NUM"}
    if reverse:
        env.pop("CUDA_VISIBLE_DEVICES", None)
        indices = reversed(range(len(chip_info._rocr_gpus())))
        env["HIP_VISIBLE_DEVICES"] = ",".join(map(str, indices))
    probe = [sys.executable, "-c", _PROBE, os.path.dirname(chip_info.__file__)]
    out = subprocess.run(probe, env=env, capture_output=True, text=True, check=True)
    kfd_open, kfd, hip = json.loads(out.stdout.splitlines()[-1])
    assert not kfd_open
    assert kfd == hip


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
    "gfx, cu, mode, cu_nums",
    [
        ("gfx942", 152, "DPX", (152, 304)),
        ("gfx942", 38, "CPX", (38, 304)),
        ("gfx950", 128, "DPX", (128, 256)),
        ("gfx950", 128, None, (128,)),
        ("gfx942", 304, "SPX", (304,)),
        ("gfx942", 80, "SPX", (80,)),  # MI308X
        ("gfx942", 228, "SPX", (228,)),  # MI300A
        ("gfx90a", 104, None, (104,)),
    ],
)
def test_only_partitions_use_full_chip_rows(tuned, gfx, cu, mode, cu_nums):
    """A partition falls back to the rows of its full chip; other GPUs match exactly."""
    tuned(gfx, cu, mode)
    tuned(gfx, cu, mode)
    assert chip_info.get_tuned_cu_nums() == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0]) == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0] + 1) == (cu_nums[0] + 1,)


def test_fallback_env_off_keeps_the_exact_cu_count(tuned, monkeypatch):
    monkeypatch.setenv("AITER_TUNED_CU_FALLBACK", "0")
    tuned("gfx942", 152, "DPX")
    assert chip_info.get_tuned_cu_nums() == (152,)
    assert chip_info.get_tuned_cu_nums(152, device=0) == (152,)


def test_each_device_uses_its_own_partition(tuned, monkeypatch):
    tuned("gfx942", 304, "SPX")
    tuned("gfx942", 152, "DPX")
    assert chip_info.get_tuned_cu_nums(device=0) == (304,)
    assert chip_info.get_tuned_cu_nums(152, device=1) == (152, 304)
    assert chip_info.get_tuned_cu_nums(152, device=0) == (152,)
    assert chip_info.get_tuned_cu_nums(304) == (304,)  # current device 0
    monkeypatch.setattr(chip_info, "_current_device", lambda: 1)
    assert chip_info.get_tuned_cu_nums(152) == (152, 304)


def test_same_gpus_need_no_device_query(tuned, monkeypatch):
    """Tuned lookups run per call; on a node of one GPU kind they query no device."""
    tuned("gfx942", 152, "DPX")
    tuned("gfx942", 152, "DPX")
    calls = []
    monkeypatch.setattr(chip_info, "_current_device", lambda: calls.append(0) or 0)
    for _ in range(3):
        assert chip_info.get_tuned_cu_nums(152) == (152, 304)
    assert calls == []


def test_no_gpu_uses_exact_rows(tuned):
    """An AOT dry run has no GPU. Its lookups use exact rows and start no HIP."""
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
    tuned(gfx, cu, mode)
    tuned(gfx, cu, mode)
    assert chip_info.get_tuned_cu_nums(cu_nums[0]) == cu_nums
    assert chip_info.get_tuned_cu_nums(cu_nums[0], device=1) == cu_nums


def test_partition_builds_full_chip_rows(tuned, monkeypatch):
    """A build on a partition also builds the full chip, and starts no HIP."""
    tuned("gfx942", 152, "DPX")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 152)
    assert chip_info.get_build_targets() == [("gfx942", 152), ("gfx942", 304)]


def test_find_tuned_cu_row_prefers_the_own_cu_count(tuned):
    tuned("gfx942", 152, "DPX")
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
