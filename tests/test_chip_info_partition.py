# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests of get_num_compute_partitions: with a fake KFD topology and
PCI sysfs, and on the sysfs of this node. Also tests get_tuned_cu_nums,
find_tuned_cu_row and get_build_targets on the fake tree."""

import errno
import glob
import os
import sys
from pathlib import Path

import pytest

# Import the utilities directly, without importing GPU-dependent aiter ops.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import chip_info


@pytest.fixture
def gpus(monkeypatch, tmp_path):
    """Fake KFD topology and PCI sysfs. gpus(mode, xccs) adds a GPU with one
    partition (KFD node) per entry of xccs, which is its XCC count. KFD fails
    the read of a partition in hide, as for a GPU outside the device cgroup."""
    kfd, pci = tmp_path / "kfd", tmp_path / "pci"
    monkeypatch.setattr(chip_info, "_KFD_TOPOLOGY_NODES", str(kfd))
    monkeypatch.setattr(chip_info, "_SYSFS_PCI_DEVICES", str(pci))
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    monkeypatch.setattr(chip_info, "load_hip_runtime", lambda: pytest.fail("HIP"))
    monkeypatch.setattr(chip_info, "_gpu_info_output", lambda: pytest.fail("rocminfo"))
    monkeypatch.setattr(chip_info, "_hip_visible_gpus", lambda: pytest.fail("HIP"))
    unreadable = set()

    def kfd_open(path, *args, **kwargs):
        if str(path) in unreadable:
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), str(path))
        return open(path, *args, **kwargs)

    monkeypatch.setattr(chip_info, "open", kfd_open, raising=False)
    (kfd / "0").mkdir(parents=True)
    (kfd / "0" / "properties").write_text("cpu_cores_count 96\nsimd_count 0\n")
    pci.mkdir()

    def add(mode, xccs, bus=None, domain=0, device=0, hide=(), high_bits=False):
        bus = 0x0C + 0x16 * len(list(pci.iterdir())) if bus is None else bus
        for k, xcc in enumerate(xccs):
            node = kfd / str(len(list(kfd.iterdir())))
            node.mkdir()
            function = k << 28 if high_bits else k
            (node / "properties").write_text(
                f"cpu_cores_count 0\nsimd_count {xcc * 38 * 4}\nsimd_per_cu 4\n"
                f"location_id {bus << 8 | device << 3 | function}\n"
                f"domain {domain}\nnum_xcc {xcc}\nlines of other shapes\n"
            )
            if k in hide:
                unreadable.add(str(node / "properties"))
        gpu = pci / f"{domain:04x}:{bus:02x}:{device:02x}.0"
        gpu.mkdir()
        if mode is not None:
            (gpu / "current_compute_partition").write_text(f"{mode}\n")
        return gpu

    add.unreadable = unreadable
    chip_info.get_num_compute_partitions.cache_clear()
    yield add
    chip_info.get_num_compute_partitions.cache_clear()


@pytest.mark.parametrize(
    "mode, xccs, count",
    [
        ("SPX", [8], 1),  # MI300X
        ("DPX", [4] * 2, 2),
        ("TPX", [2] * 3, 3),  # MI300A
        ("QPX", [2] * 4, 4),  # MI350X
        ("CPX", [1] * 8, 8),
        ("CPX", [1] * 4, 4),  # MI308X: 4 XCCs
    ],
)
def test_count_of_each_mode(gpus, mode, xccs, count):
    gpus(mode, xccs)
    gpus(mode, xccs)
    assert chip_info.get_num_compute_partitions() == count


@pytest.mark.parametrize("high_bits", [False, True])
def test_each_partition_reads_its_gpu(gpus, high_bits):
    """The PCI device of a node has the domain, bus and device of location_id."""
    gpus("CPX", [1] * 8, bus=0xDF, domain=0xA, device=0x12, high_bits=high_bits)
    gpus("CPX", [1] * 8, bus=0xDF, domain=0xB, device=0x03, high_bits=high_bits)
    assert chip_info.get_num_compute_partitions() == 8


@pytest.mark.parametrize(
    "mode, xccs, hide, count",
    [
        ("DPX", [4] * 2, {0}, 2),  # the pod of partition 1 of a DPX GPU in CI
        ("QPX", [2] * 4, {1, 2}, 4),
        ("SPX", [8], set(), 1),
    ],
)
def test_pod_reads_the_mode_of_its_gpu(gpus, mode, xccs, hide, count):
    gpus(mode, xccs, hide=hide)
    gpus("CPX", [1] * 8, hide=range(8))  # a GPU of another pod, in another mode
    assert chip_info.get_num_compute_partitions() == count


@pytest.mark.parametrize("hide", [{3}, set()])
def test_cpx_count_needs_every_node(gpus, hide):
    """Only a process that reads every KFD node knows the XCC count of a CPX
    GPU. A hidden node can be a node of any GPU."""
    gpus("CPX", [1] * 8, hide=hide)
    gpus("SPX", [8], hide={0})
    assert chip_info.get_num_compute_partitions() is None


@pytest.mark.parametrize(
    "node",
    [
        [("CPX", [1] * 8), ("SPX", [8])],
        [("DPX", [4] * 2), ("QPX", [2] * 4)],
        [("DPX", [4] * 2), (None, [8])],
        [("DPX", [4] * 3)],
        [("SPX", [4] * 2)],
        [("DPX", [4])],
        [("QPX", [1] * 3)],
        [("CPX", [4] * 2)],
        [("CPX", [1, 2])],
        [("UNKNOWN", [8])],
        [("", [8])],
        [],
    ],
)
def test_facts_that_disagree_give_none(gpus, node):
    for mode, xccs in node:
        gpus(mode, xccs)
    assert chip_info.get_num_compute_partitions() is None


def test_no_kfd_topology_gives_none(gpus, monkeypatch, tmp_path):
    monkeypatch.setattr(chip_info, "_KFD_TOPOLOGY_NODES", str(tmp_path / "none"))
    assert chip_info.get_num_compute_partitions() is None


@pytest.mark.parametrize("damage", ["unreadable", "binary", "directory"])
def test_bad_mode_file_gives_none(gpus, damage):
    gpus("DPX", [4] * 2)
    mode = gpus("DPX", [4] * 2) / "current_compute_partition"
    if damage == "unreadable":
        gpus.unreadable.add(str(mode))
    elif damage == "binary":
        mode.write_bytes(b"\xff\xfe\n")
    else:
        mode.unlink()
        mode.mkdir()
    assert chip_info.get_num_compute_partitions() is None


@pytest.mark.parametrize(
    "properties",
    [
        "simd_count x\n",
        "location_id 3072\ndomain 0\nnum_xcc 4\n",
        "simd_count 608\nlocation_id 3072\nnum_xcc 4\n",
        "simd_count 608\nlocation_id 3072\ndomain 0\n",
        "simd_count 608\ndomain 0\nnum_xcc 4\n",
        # A GPU of its own, in another mode, whose node has no num_xcc.
        "simd_count 608\nlocation_id 8704\ndomain 0\n",
    ],
)
@pytest.mark.parametrize(
    "mode, xccs, count", [("DPX", [4] * 2, 2), ("CPX", [1] * 8, None)]
)
def test_bad_kfd_node_counts_as_hidden(gpus, properties, mode, xccs, count):
    gpus(mode, xccs)
    gpus("SPX", [], bus=0x22)
    node = Path(chip_info._KFD_TOPOLOGY_NODES) / "99"
    node.mkdir()
    (node / "properties").write_text(properties)
    assert chip_info.get_num_compute_partitions() == count


def test_aot_replay_has_no_partitions(gpus, monkeypatch):
    gpus("DPX", [4] * 2)
    monkeypatch.setenv("AITER_AOT_REPLAY", "1")
    monkeypatch.setenv("GPU_ARCHS", "gfx942;gfx950")
    with pytest.raises(RuntimeError, match="GPU_ARCHS"):
        chip_info.get_num_compute_partitions()
    monkeypatch.setenv("GPU_ARCHS", "gfx942")
    assert chip_info.get_num_compute_partitions() is None


def test_count_is_read_once(gpus):
    mode = gpus("DPX", [4] * 2) / "current_compute_partition"
    assert chip_info.get_num_compute_partitions() == 2
    mode.write_text("SPX\n")
    assert chip_info.get_num_compute_partitions() == 2
    chip_info.get_num_compute_partitions.cache_clear()
    assert chip_info.get_num_compute_partitions() is None


def test_count_is_a_constant_under_torch_compile(gpus):
    torch = pytest.importorskip("torch")
    gpus("DPX", [4] * 2)
    torch._dynamo.reset()
    scale = torch.compile(
        lambda x: x * chip_info.get_num_compute_partitions(),
        backend="eager",
        fullgraph=True,
    )
    assert scale(torch.ones(1)).item() == 2
    torch._dynamo.reset()


_COUNTS = {"SPX": 1, "DPX": 2, "TPX": 3, "QPX": 4}


def _reads_a_gpu_node():
    for path in glob.glob(f"{chip_info._KFD_TOPOLOGY_NODES}/*/properties"):
        try:
            if "\nsimd_count 0\n" not in "\n" + Path(path).read_text():
                return True
        except OSError:
            continue
    return False


@pytest.mark.skipif(not os.path.exists("/dev/kfd"), reason="needs an AMD GPU")
def test_this_node(monkeypatch):
    """On this node, the count is that of the mode which every GPU of the
    amdgpu driver reports, or None without a mode. Needs neither HIP nor torch."""
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    modes = set()
    for gpu in glob.glob("/sys/bus/pci/drivers/amdgpu/*:*"):
        path = Path(gpu, "current_compute_partition")
        modes.add(path.read_text().strip() if path.exists() else None)
    if len(modes) != 1 or modes - {None, *_COUNTS}:
        pytest.skip(f"the GPUs of this node report {modes}")
    if not _reads_a_gpu_node():
        pytest.skip("this process can read no KFD node of a GPU")
    chip_info.get_num_compute_partitions.cache_clear()
    try:
        count = chip_info.get_num_compute_partitions()
    finally:
        chip_info.get_num_compute_partitions.cache_clear()
    mode = modes.pop()
    assert count == (_COUNTS[mode] if mode else None)


@pytest.fixture
def tuned(gpus, monkeypatch):
    """gpus, with no CU_NUM and the tuned CU counts cleared."""
    for name in ("CU_NUM", "AITER_TUNED_CU_FALLBACK", "GPU_ARCHS"):
        monkeypatch.delenv(name, raising=False)
    chip_info.get_tuned_cu_nums.cache_clear()
    yield gpus
    chip_info.get_tuned_cu_nums.cache_clear()


@pytest.mark.parametrize(
    "mode, xccs, cu, cu_nums",
    [
        ("DPX", [4] * 2, 152, (152, 304)),  # MI300X
        ("CPX", [1] * 8, 38, (38, 304)),
        ("CPX", [1] * 4, 20, (20, 80)),  # MI308X
        ("TPX", [2] * 3, 76, (76, 228)),  # MI300A
        ("QPX", [2] * 4, 64, (64, 256)),  # MI355X
        ("SPX", [8], 304, (304,)),
        ("SPX", [4], 80, (80,)),  # MI308X
        (None, [1], 104, (104,)),  # no mode, e.g. MI250X
    ],
)
def test_only_partitions_use_full_chip_rows(tuned, mode, xccs, cu, cu_nums):
    """A partition falls back to the rows of its full chip; other GPUs match exactly."""
    tuned(mode, xccs)
    tuned(mode, xccs)
    assert chip_info.get_tuned_cu_nums(cu) == cu_nums


@pytest.mark.parametrize(
    "env", [{"AITER_TUNED_CU_FALLBACK": "0"}, {"CU_NUM": "152"}, {"CU_NUM": "80"}]
)
def test_env_keeps_the_exact_cu_count(tuned, monkeypatch, env):
    """A CU count that CU_NUM sets need not be the CU count of a partition."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    tuned("DPX", [4] * 2)
    cu = int(env.get("CU_NUM", 152))
    assert chip_info.get_tuned_cu_nums(cu) == (cu,)


def test_partition_builds_full_chip_rows(tuned, monkeypatch):
    """A build on a partition also builds the full chip, and starts no HIP."""
    tuned("DPX", [4] * 2)
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 152)
    assert chip_info.get_build_targets() == [("gfx942", 152), ("gfx942", 304)]


def test_find_tuned_cu_row_prefers_the_own_cu_count(tuned):
    tuned("DPX", [4] * 2)
    table = {
        ("gfx942", 152, 1): "own",
        ("gfx942", 304, 1): "full",
        ("gfx942", 304, 2): "full",
    }
    key = lambda shape: lambda cu: ("gfx942", cu, shape)
    assert chip_info.find_tuned_cu_row(table, key(1), "gfx942", 152, "t") == "own"
    assert chip_info.find_tuned_cu_row(table, key(2), "gfx942", 152, "t") == "full"
    assert chip_info.find_tuned_cu_row(table, key(3), "gfx942", 152, "t") is None
