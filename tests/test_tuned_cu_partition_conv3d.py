# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Conv3d tuned-tile lookup on compute partitions, with the partition mocked.

Device 0 is an MI355X in SPX mode (256 CUs) and device 1 a partition of an
MI355X in DPX mode (128 CUs).
"""

import pytest
import torch

from aiter.jit.utils import chip_info
from aiter.ops.flydsl import conv3d_gfx1250, conv_kernels

DEVICES = {0: (256,), 1: (128, 256)}
KEY = (1, 2, 3)


@pytest.fixture
def gpus(monkeypatch):
    """Mock the two devices, with current as the current device."""

    def run(current):
        monkeypatch.setattr(chip_info, "_tuned_cu_nums_of_device", DEVICES.get)
        monkeypatch.setattr(chip_info, "_shared_tuned_cu_nums", lambda: None)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
        monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx950")
        monkeypatch.setattr(chip_info, "get_cu_num", lambda: DEVICES[current][0])

    return run


@pytest.fixture
def lookup(gpus, monkeypatch):
    """Run the lookup on device with current as the current device."""

    def run(exact, borrow, device, current):
        gpus(current)
        table = {("gfx950", cu, *KEY): hit for cu, hit in exact.items()}
        monkeypatch.setattr(conv_kernels, "_load_tuned_table", lambda: table)
        borrowed, logged = [], []

        def borrow_tile(dev, key, cu):
            borrowed.append(cu)
            return borrow.get(dev[1])

        monkeypatch.setattr(conv_kernels, "_borrow_tuned_tile", borrow_tile)
        monkeypatch.setattr(
            conv_kernels,
            "_log_tuned_lookup",
            lambda _, dev, *__, **___: logged.append(dev),
        )
        hit = conv_kernels._lookup_tuned_tile(KEY, torch.device("cuda", device))
        # A borrowed tile must fill the CUs of the device of the lookup.
        assert set(borrowed) <= {DEVICES[device][0]}
        return hit, logged

    return run


@pytest.mark.parametrize(
    "exact, borrow, device, current, expected",
    [
        ({256: "full_chip"}, {}, 1, 1, "full_chip"),
        ({128: "own"}, {}, 1, 1, "own"),
        ({256: "full_chip"}, {128: "own_borrowed"}, 1, 1, "full_chip"),
        ({}, {128: "own_borrowed", 256: "full_borrowed"}, 1, 1, "own_borrowed"),
        ({}, {256: "full_borrowed"}, 1, 1, "full_borrowed"),
        ({128: "own"}, {}, 0, 0, None),  # device 0 is no partition
        # The CU counts come from the device argument, not the current device.
        ({128: "own", 256: "full_chip"}, {}, 1, 0, "own"),
        ({}, {256: "full_borrowed"}, 1, 0, "full_borrowed"),
        ({256: "full_chip"}, {}, 0, 1, "full_chip"),
    ],
)
def test_conv3d_lookup(lookup, exact, borrow, device, current, expected):
    assert lookup(exact, borrow, device, current)[0] == expected


def test_conv3d_lookup_logs_the_cu_count_of_the_row(lookup):
    hit, logged = lookup({256: "full_chip"}, {}, 1, 1)
    assert (hit, logged) == ("full_chip", [("gfx950", 256)])


@pytest.fixture
def tuned_table(monkeypatch):
    """Set the table that the lookup and the real _borrow_tuned_tile read."""

    def run(table):
        monkeypatch.setattr(conv_kernels, "_load_tuned_table", lambda: table)
        conv_kernels._tuned_rows_by_layer.cache_clear()

    yield run
    conv_kernels._tuned_rows_by_layer.cache_clear()


def conv_key(hw):
    """3x3 conv, 96 to 128 channels, of a 1 x hw x hw input; npq is hw * hw."""
    return (1, 96, 1, hw, hw, 128, 1, 3, 3, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, False)


@pytest.mark.parametrize(
    "hw, device, borrowed",
    [
        (128, 1, True),  # 1024 waves fill 128 CUs but not 256 CUs
        (128, 0, False),
        (96, 1, False),  # 576 waves do not fill 128 CUs
    ],
)
def test_conv3d_borrowed_full_chip_tile_fills_the_partition(
    gpus, tuned_table, hw, device, borrowed
):
    gpus(device)
    tile = (128, 128, 2, 4)
    tuned_table({("gfx950", 256, *conv_key(176)): (tile, 8, 1, 1, {})})
    hit = conv_kernels._lookup_tuned_tile(conv_key(hw), torch.device("cuda", device))
    assert hit == ((tile, 8, None, 1, {}) if borrowed else None)


@pytest.mark.parametrize(
    "pick_tile",
    [
        lambda device: conv_kernels._pick_tile(2048, 384, 1, device),
        lambda device: conv3d_gfx1250._pick_tile(2048, 384, 1, device, 32, 64),
    ],
    ids=["gfx950", "gfx1250"],
)
def test_conv3d_heuristic_uses_the_cu_count_of_the_device(gpus, pick_tile):
    picks = {}
    for device, current in ((0, 0), (1, 1), (1, 0)):
        gpus(current)
        picks[device, current] = pick_tile(torch.device("cuda", device))
    assert picks[1, 0] == picks[1, 1] != picks[0, 0]
