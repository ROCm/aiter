# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A4W4 tuned-row lookups on compute partitions, with the partition mocked."""

import pytest
import torch

from aiter.jit.utils import chip_info
from aiter.ops import gemm_op_a4w4, gemm_op_common

MI355X_DPX = ("gfx950", (128, 256))
MI355X_QPX = ("gfx950", (64, 256))
MI350P = ("gfx950", (128,))
GFX1250_HALF = ("gfx1250", (128, 256))
GFX1250 = ("gfx1250", (256,))


@pytest.fixture
def device(monkeypatch):
    """Make the current GPU a gfx with the given tuned CU counts."""

    def install(gpu):
        gfx, cu_nums = gpu
        monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", lambda _: cu_nums)
        monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: cu_nums)
        monkeypatch.setattr(gemm_op_a4w4, "get_gfx", lambda: gfx)
        monkeypatch.setattr(gemm_op_a4w4, "get_cu_num", lambda: cu_nums[0])

    return install


A4W4_TABLE = {
    ("gfx950", 256, 1024, 3072, 1536): {"kernelName": "full_chip", "splitK": 0},
    ("gfx950", 128, 1024, 7168, 512): {"kernelName": "own_128", "splitK": 0},
    ("gfx950", 256, 1024, 7168, 512): {"kernelName": "full_chip", "splitK": 0},
}


@pytest.mark.parametrize(
    "gpu, n, k, expected",
    [
        (MI355X_DPX, 3072, 1536, "full_chip"),
        (MI355X_QPX, 3072, 1536, "full_chip"),
        (MI355X_DPX, 7168, 512, "own_128"),
        (MI350P, 3072, 1536, None),  # MI350P is no partition
    ],
)
def test_a4w4_lookup(device, monkeypatch, gpu, n, k, expected):
    device(gpu)
    lookup = gemm_op_a4w4.get_GEMM_config
    monkeypatch.setattr(lookup, "gemm_dict", A4W4_TABLE, False)
    monkeypatch.setattr(lookup, "has_gfx", True, False)
    monkeypatch.setattr(gemm_op_common, "get_padded_m", lambda m, n, k, gl: m)
    lookup.cache_clear()
    config = lookup(1024, n, k)
    assert (config and config["kernelName"]) == expected


@pytest.mark.parametrize(
    "gpu, m, expected",
    [
        (GFX1250_HALF, 1024, ("asm", "own_128")),
        (GFX1250_HALF, 1000, ("asm", "full_chip")),  # exact M before padded M
        (GFX1250, 1024, ("asm", "full_chip_m1024")),
        (("gfx1250", (128,)), 1000, ("asm", "own_128")),  # no partition
    ],
)
def test_a4w4_mxscale_lookup(device, monkeypatch, gpu, m, expected):
    device(gpu)
    rows = {
        ("gfx1250", 256, 1024, 4096, 4096): ("asm", "full_chip_m1024"),
        ("gfx1250", 256, 1000, 4096, 4096): ("asm", "full_chip"),
        ("gfx1250", 128, 1024, 4096, 4096): ("asm", "own_128"),
    }
    monkeypatch.setattr(gemm_op_a4w4, "_load_a4w4_mxscale_tuned", lambda _: rows)
    monkeypatch.setattr(gemm_op_a4w4, "get_padded_m", lambda m, n, k, gl: 1024)
    monkeypatch.setattr(gemm_op_a4w4, "flydsl_a4w4_fallback_kernel", lambda *_: None)
    gemm_op_a4w4._a4w4_mxscale_config.cache_clear()
    assert gemm_op_a4w4._a4w4_mxscale_config(m, 4096, 4096) == expected


def test_a4w4_lookup_per_device(monkeypatch):
    """GPUs of one node in SPX and DPX mode each get the rows of their own CU count."""
    cu_nums = {0: (256,), 1: (128, 256)}
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", cu_nums.get)
    monkeypatch.setattr(gemm_op_a4w4, "get_gfx", lambda: "gfx950")
    monkeypatch.setattr(
        gemm_op_a4w4, "get_cu_num_device", lambda d: cu_nums[d][0], raising=False
    )
    lookup = gemm_op_a4w4.get_GEMM_config
    monkeypatch.setattr(lookup, "gemm_dict", A4W4_TABLE, False)
    monkeypatch.setattr(lookup, "has_gfx", True, False)
    lookup.cache_clear()
    names = [lookup(1024, 7168, 512, device=d)["kernelName"] for d in (0, 1)]
    assert names == ["full_chip", "own_128"]


def test_a4w4_mxscale_lookup_per_device(monkeypatch):
    """The gfx1250 table also takes the CU counts of the given device."""
    cu_nums = {0: (256,), 1: (128, 256)}
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", cu_nums.get)
    monkeypatch.setattr(gemm_op_a4w4, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(
        gemm_op_a4w4, "get_cu_num_device", lambda d: cu_nums[d][0], raising=False
    )
    rows = {
        ("gfx1250", 256, 1024, 4096, 4096): ("asm", "full_chip"),
        ("gfx1250", 128, 1024, 4096, 4096): ("asm", "own_128"),
    }
    monkeypatch.setattr(gemm_op_a4w4, "_load_a4w4_mxscale_tuned", lambda _: rows)
    gemm_op_a4w4._a4w4_mxscale_config.cache_clear()
    names = [gemm_op_a4w4._a4w4_mxscale_config(1024, 4096, 4096, d) for d in (0, 1)]
    assert names == [("asm", "full_chip"), ("asm", "own_128")]


def test_a4w4_lookup_without_device(device, monkeypatch):
    """A lookup without a device keeps apart an MI355X DPX partition and an
    MI350P, which both have 128 CUs."""
    lookup = gemm_op_a4w4.get_GEMM_config
    monkeypatch.setattr(lookup, "gemm_dict", A4W4_TABLE, False)
    monkeypatch.setattr(lookup, "has_gfx", True, False)
    monkeypatch.setattr(gemm_op_common, "get_padded_m", lambda m, n, k, gl: m)
    lookup.cache_clear()
    names = []
    for gpu in (MI355X_DPX, MI350P):
        device(gpu)
        config = lookup(1024, 3072, 1536)
        names.append(config and config["kernelName"])
    assert names == ["full_chip", None]


def test_a4w4_mxscale_lookup_without_device(device, monkeypatch):
    """The gfx1250 lookup without a device also keeps them apart."""
    rows = {("gfx1250", 256, 1024, 4096, 4096): ("asm", "full_chip")}
    monkeypatch.setattr(gemm_op_a4w4, "_load_a4w4_mxscale_tuned", lambda _: rows)
    monkeypatch.setattr(gemm_op_a4w4, "get_padded_m", lambda m, n, k, gl: m)
    monkeypatch.setattr(gemm_op_a4w4, "flydsl_a4w4_fallback_kernel", lambda *_: None)
    gemm_op_a4w4._a4w4_mxscale_config.cache_clear()
    names = []
    for gpu in (GFX1250_HALF, ("gfx1250", (128,))):
        device(gpu)
        names.append(gemm_op_a4w4._a4w4_mxscale_config(1024, 4096, 4096))
    assert names == [("asm", "full_chip"), None]


def test_a4w4_unbuilt_full_chip_kernel(device, monkeypatch):
    """A full-chip CK row whose kernel the module lacks takes the untuned path.

    A module built without the full-chip CU count (from before the partition
    fallback, or with CU_NUM set) has no full-chip CK kernels.
    """
    device(MI355X_DPX)
    lookup = gemm_op_a4w4.get_GEMM_config
    row = {"kernelName": "ck_full_chip", "splitK": 2}
    monkeypatch.setattr(lookup, "gemm_dict", {("gfx950", 256, 32, 64, 256): row}, False)
    monkeypatch.setattr(lookup, "has_gfx", True, False)
    lookup.cache_clear()
    monkeypatch.setattr(gemm_op_a4w4, "_A4W4_UNBUILT_CK", set(), raising=False)

    def unbuilt(*args, **kwargs):
        raise RuntimeError(
            "kernel 'ck_full_chip' is not present in the compiled registry"
        )

    asm = []
    monkeypatch.setattr(gemm_op_a4w4, "gemm_a4w4_blockscale", unbuilt)
    monkeypatch.setattr(
        gemm_op_a4w4,
        "gemm_a4w4_asm",
        lambda *args, log2_k_split, **_: asm.append((args[5], log2_k_split)),
    )
    a = torch.empty(32, 128, dtype=torch.uint8)
    b = torch.empty(64, 128, dtype=torch.uint8)
    a_scale = torch.empty(32, 8, dtype=torch.uint8)
    b_scale = torch.empty(64, 8, dtype=torch.uint8)
    for _ in range(2):
        gemm_op_a4w4.gemm_a4w4(a, b, a_scale, b_scale)
    assert asm == [("", 0), ("", 0)]
