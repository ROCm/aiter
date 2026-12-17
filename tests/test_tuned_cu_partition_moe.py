# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused MoE tuned-row lookups on compute partitions, with the partition mocked."""

import importlib

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils import chip_info
from aiter.ops.flydsl import moe_a16w4_policy
from aiter.ops.flydsl.moe_common import GateMode

fused_moe = importlib.import_module("aiter.fused_moe")

MI300X_DPX = (152, 304)
MI308X = (80,)
MI355X_DPX = (128, 256)
MI350P = (128,)
BF16 = str(torch.bfloat16)
HY4_FHMOE = {
    "model_dim": 6144,
    "inter_dim": 256,
    "experts": 257,
    "topk": 9,
    "dtype": torch.bfloat16,
    "hidden_pad": 0,
    "intermediate_pad": 0,
    "gate_mode": GateMode.INTERLEAVE,
    "doweight_stage1": False,
}


class Hit(Exception):
    pass


class Table(dict):
    """A tuned table that stops get_2stage_cfgs at the first row it finds."""

    def get(self, key, default=None):
        if key in self:
            raise Hit(key[1:3])
        return default


def moe_key(cu, token, act=str(ActivationType.Silu)):
    return ("gfx942", cu, token, 4096, 384, 128, 8, act, BF16, BF16, BF16) + (
        str(QuantType.No),
        True,
        False,
    )


@pytest.mark.parametrize(
    "cu_nums, token, rows, expected",
    [
        (MI300X_DPX, 64, [(304, 64)], (304, 64)),
        (MI300X_DPX, 64, [(152, 64), (304, 64)], (152, 64)),
        # The exact token of the full chip comes before a smaller token tier.
        (MI300X_DPX, 131072, [(152, 32768), (304, 131072)], (304, 131072)),
        (MI300X_DPX, 131072, [(304, 32768)], (304, 32768)),
        (MI308X, 64, [(80, 64), (304, 64)], (80, 64)),
    ],
)
def test_fused_moe_lookup_order(monkeypatch, cu_nums, token, rows, expected):
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", lambda _: cu_nums)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: cu_nums)
    monkeypatch.setattr(fused_moe, "get_cu_num", lambda: cu_nums[0])
    monkeypatch.setattr(fused_moe, "get_gfx_runtime", lambda: "gfx942")
    primary = Table({moe_key(cu, t): {} for cu, t in rows})
    monkeypatch.setattr(fused_moe, "cfg_2stages", (primary, Table()))
    fused_moe.get_2stage_cfgs.cache_clear()
    with pytest.raises(Hit) as hit:
        fused_moe.get_2stage_cfgs(
            token,
            4096,
            384,
            128,
            8,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            QuantType.No,
            True,
            ActivationType.Silu,
            False,
            0,
            0,
        )
    fused_moe.get_2stage_cfgs.cache_clear()
    assert hit.value.args[0] == expected


def test_padded_mxfp4_call_reaches_the_full_chip_row_of_its_logical_width(
    monkeypatch,
):
    cu_nums = (128, 256)
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", lambda _: cu_nums)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: cu_nums)
    monkeypatch.setattr(fused_moe, "get_cu_num", lambda: cu_nums[0])
    monkeypatch.setattr(fused_moe, "get_gfx_runtime", lambda: "gfx950")
    fp4 = str(dtypes.fp4x2)
    key = ("gfx950", 256, 64, 7168, 512, 256, 8, str(ActivationType.Silu), BF16, fp4)
    key += (fp4, str(QuantType.per_1x32), True, False)
    monkeypatch.setattr(fused_moe, "cfg_2stages", (Table({key: {}}), Table()))
    args = (64, 7168, 640, 256, 8, torch.bfloat16, dtypes.fp4x2, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Silu, False, 0, 128)
    fused_moe.get_2stage_cfgs.cache_clear()
    with pytest.raises(Hit) as hit:
        fused_moe.get_2stage_cfgs(*args)
    fused_moe.get_2stage_cfgs.cache_clear()
    assert hit.value.args[0] == (256, 64)


def test_full_chip_flydsl_blockscale_row_runs_on_a_partition(monkeypatch):
    """The row is tuned for the call's activation at the full chip's CU count."""
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", lambda _: MI300X_DPX)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: MI300X_DPX)
    monkeypatch.setattr(fused_moe, "get_cu_num", lambda: MI300X_DPX[0])
    monkeypatch.setattr(fused_moe, "get_gfx_runtime", lambda: "gfx942")
    fp8 = str(dtypes.fp8)
    key = ("gfx942", 304, 64, 6144, 768, 128, 4, str(ActivationType.Silu), BF16, fp8)
    key += (fp8, str(QuantType.per_1x128), True, False)
    name = "impl__flydsl_gfx942__16_256_256_True:atomic:0:nt-s8"
    row = {"block_m": 16, "ksplit": 0, "kernelName1": name}
    monkeypatch.setattr(fused_moe, "cfg_2stages", ({key: row}, {}))
    args = (64, 6144, 768, 128, 4, torch.bfloat16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
    fused_moe.get_2stage_cfgs.cache_clear()
    try:
        metadata = fused_moe.get_2stage_cfgs(*args)
    finally:
        fused_moe.get_2stage_cfgs.cache_clear()
    assert metadata.full_impl is not None and metadata.block_m == 16


@pytest.mark.parametrize(
    "cu_nums, expected", [(MI300X_DPX, "full_chip"), (MI308X, None)]
)
def test_moe_a16w4_lookup(monkeypatch, cu_nums, expected):
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", lambda _: cu_nums)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: cu_nums)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: cu_nums[0])
    key = ("gfx942", 304, 8, 5120, 384, 288, 384, 6, 10.0)
    monkeypatch.setattr(moe_a16w4_policy, "_TUNED_TILES", {key: "full_chip"})
    tiles = moe_a16w4_policy.get_a16w4_tuned_tiles(
        8,
        5120,
        384,
        288,
        384,
        6,
        act="silu_clamped",
        activation_bf16=True,
        swiglu_limit=10.0,
    )
    assert tiles == expected


def test_dp_shared_expert_lookup_follows_the_current_device(monkeypatch):
    """Both GPUs have 128 CUs, but only device 1 is a partition (MI355X DPX)."""
    from aiter import fused_moe_dp_shared_expert as dp_moe

    devices = {0: MI350P, 1: MI355X_DPX}
    current = [1]
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", devices.get)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(dp_moe, "get_cu_num", lambda: 128)
    monkeypatch.setattr(dp_moe, "get_gfx_runtime", lambda: "gfx950")
    row = {"ksplit": 0, "kernelName1": "ck2stages_a", "kernelName2": "ck2stages_b"}
    table = {("gfx950",) + moe_key(256, 64)[1:]: {**row, "block_m": 64}}
    monkeypatch.setattr(dp_moe, "cfg_2stages", table)
    args = (64, 4096, 384, 128, 8, torch.bfloat16, torch.bfloat16, torch.bfloat16)
    args += (QuantType.No, True, ActivationType.Silu, False)
    dp_moe.get_2stage_cfgs.cache_clear()
    try:
        assert dp_moe.get_2stage_cfgs(*args).block_m == 64
        current[0] = 0
        assert dp_moe.get_2stage_cfgs(*args).block_m == 32  # no row: heuristic
    finally:
        dp_moe.get_2stage_cfgs.cache_clear()


@pytest.mark.parametrize("lookup", ["get_2stage_cfgs", "_staged_2stage_cfgs"])
def test_fused_moe_lookup_follows_the_current_device(monkeypatch, lookup):
    """Both GPUs have 128 CUs, but only device 1 is a partition (MI355X DPX)."""
    devices = {0: MI350P, 1: MI355X_DPX}
    current = [1]
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", devices.get)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(fused_moe, "get_cu_num", lambda: 128)
    monkeypatch.setattr(fused_moe, "get_gfx_runtime", lambda: "gfx950")
    row = {"ksplit": 0, "kernelName1": "ck2stages_a", "kernelName2": "ck2stages_b"}
    table = {
        ("gfx950",) + moe_key(256, 131072)[1:]: {**row, "block_m": 32},
        ("gfx950",) + moe_key(128, 32768)[1:]: {**row, "block_m": 64},
    }
    monkeypatch.setattr(fused_moe, "cfg_2stages", (table, {}))
    args = (131072, 4096, 384, 128, 8, torch.bfloat16, torch.bfloat16, torch.bfloat16)
    args += (QuantType.No, True, ActivationType.Silu, False, 0, 0)
    fused_moe.get_2stage_cfgs.cache_clear()
    try:
        assert getattr(fused_moe, lookup)(*args).block_m == 32
        current[0] = 0
        assert getattr(fused_moe, lookup)(*args).block_m == 64
    finally:
        fused_moe.get_2stage_cfgs.cache_clear()


@pytest.mark.parametrize(
    "check, kwargs",
    [("supports_dsv4_i384_fhmoe", {}), ("supports_mxfp8_fhmoe_config", HY4_FHMOE)],
)
def test_fhmoe_support_check_follows_the_current_device(monkeypatch, check, kwargs):
    """Both GPUs have 128 CUs, but only device 1 is a partition (MI355X DPX)."""
    from aiter import fhmoe

    devices = {0: MI350P, 1: MI355X_DPX}
    current = [1]
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", devices.get)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(fhmoe, "get_cu_num", lambda: 128)
    monkeypatch.setattr(fhmoe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    looked_up = []

    def no_row(*_args, **_kwargs):
        looked_up.append(chip_info.get_tuned_cu_nums(128))
        raise ValueError("no row")

    monkeypatch.setattr(fused_moe, "get_2stage_cfgs", no_row)
    caches = (
        fhmoe._supports_dsv4_i384_fhmoe_config,
        fhmoe._supports_mxfp8_fhmoe_config,
    )
    for cache in caches:
        cache.cache_clear()
    try:
        assert not getattr(fhmoe, check)(64, **kwargs)
        current[0] = 0
        assert not getattr(fhmoe, check)(64, **kwargs)
    finally:
        for cache in caches:
            cache.cache_clear()
    assert looked_up == [MI355X_DPX, MI350P]


@pytest.mark.parametrize("module", ["fused_moe", "fused_moe_dp_shared_expert"])
def test_default_block_m_follows_the_current_device(monkeypatch, module):
    """Without a tuned row, block_m comes from the CU count of the current device."""
    from aiter.moev2.segments import defaults

    moe = importlib.import_module(f"aiter.{module}")
    devices = {0: (304,), 1: MI300X_DPX}
    current = [0]
    monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", devices.get)
    monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    for mod in (moe, defaults):
        monkeypatch.setattr(mod, "get_cu_num", lambda: devices[current[0]][0])
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(moe, "cfg_2stages", ({}, {}) if module == "fused_moe" else {})
    args = (256, 4096, 384, 128, 8, torch.bfloat16, torch.bfloat16, torch.bfloat16)
    args += (QuantType.No, True, ActivationType.Silu, False)
    if module == "fused_moe":
        args += (0, 0)
    for f in (moe.get_2stage_cfgs, moe.get_block_size_M, defaults.get_ksplit):
        f.cache_clear()
    try:
        assert moe.get_2stage_cfgs(*args).block_m == 32
        current[0] = 1
        assert moe.get_2stage_cfgs(*args).block_m == 128
    finally:
        for f in (moe.get_2stage_cfgs, moe.get_block_size_M, defaults.get_ksplit):
            f.cache_clear()
