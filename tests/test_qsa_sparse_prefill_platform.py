# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which QSA sparse prefill calibration a gfx942 CU count picks -- no GPU needed.

The 304-CU entry is exact-only: other CU counts keep the nearest of the rest (the
80-CU entry) and its warning.
"""

import logging

import pytest

pytest.importorskip("flydsl", reason="QSA sparse prefill is built with FlyDSL")

from aiter.ops.flydsl.kernels.qsa import sparse_prefill_common as common


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.mark.parametrize(
    "cus, key, warns",
    [(80, 80, False), (192, 80, True), (228, 80, True), (304, 304, False)],
)
def test_calibrated_key(monkeypatch, cus, key, warns):
    monkeypatch.setattr(common, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(common, "get_cu_num", lambda: cus)
    records = _Records()
    logger = logging.getLogger("aiter")
    logger.addHandler(records)
    common._calibrated.cache_clear()
    try:
        assert common._calibrated() == ("gfx942", key)
    finally:
        common._calibrated.cache_clear()
        logger.removeHandler(records)
    warned = [m for m in records.messages if "tuned only" in m]
    assert bool(warned) == warns
    if warns:
        assert f"has {cus} CUs and reuses the 80-CU MI308X settings" in warned[0]
