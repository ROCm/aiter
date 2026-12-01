# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""sdma_bitcode() refuses a MORI CCO bitcode without the SDMA functions the big-M kernel
links. CPU only: find_cco_bitcode is a stub returning a file written here."""

import sys
import types

import pytest

from aiter.ops import communication as comm

# spelled out, not comm._SDMA_SYMBOLS, so a typo there fails here
SDMA = ("cco_sdma_put_ptr_rsig__thread", "cco_sdma_signal_slot")


@pytest.mark.parametrize("present", [SDMA, SDMA[:1], SDMA[1:], ()])
def test_sdma_bitcode(monkeypatch, tmp_path, present):
    path = tmp_path / "libmori_cco_device.bc"
    path.write_bytes("".join(present).encode())
    stub = types.ModuleType("mori.cco.device.bitcode")
    stub.find_cco_bitcode = lambda cov: str(path)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    missing = ", ".join(s for s in SDMA if s not in present)
    if not missing:
        assert comm.sdma_bitcode() == str(path)
    else:
        with pytest.raises(RuntimeError, match=f"lacks {missing}, which"):
            comm.sdma_bitcode()
