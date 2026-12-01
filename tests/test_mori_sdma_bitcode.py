# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""sdma_bitcode() refuses a MORI CCO device bitcode without the SDMA device functions the
big-M MegaMoE TP kernel links (MORI before ROCm/mori#786, or its device wrapper compiled
with BUILD_CCO_SDMA off), instead of returning it for a code object that then fails to
load. No GPU or MORI install is needed: find_cco_bitcode is a stub returning a file
written here.
"""

import sys
import types

import pytest

from aiter.ops import communication as comm

# the device functions the big-M kernel links (mega_moe_tp_kernel.py, compile_signal_read)
SDMA_FUNCTIONS = ("cco_sdma_put_ptr_rsig__thread", "cco_sdma_signal_slot")
# an SDMA function of every SDMA-enabled MORI bitcode, before and after #786
OLDER_SDMA = "cco_sdma_put__thread"


def _stub_bitcode(monkeypatch, tmp_path, symbols):
    path = tmp_path / "libmori_cco_device.bc"
    # a bitcode string table holds the names back to back
    path.write_bytes(b"BC\xc0\xde" + "".join((OLDER_SDMA, *symbols)).encode())
    calls = []
    bitcode = types.ModuleType("mori.cco.device.bitcode")
    bitcode.find_cco_bitcode = lambda cov: calls.append(cov) or str(path)
    # (the import finds the full dotted name in sys.modules; no parent package needed)
    monkeypatch.setitem(sys.modules, bitcode.__name__, bitcode)
    return str(path), calls


def test_returns_bitcode_with_sdma_functions(monkeypatch, tmp_path):
    path, calls = _stub_bitcode(monkeypatch, tmp_path, SDMA_FUNCTIONS)
    assert comm.sdma_bitcode() == path
    assert calls == [6]  # code object version 6, as FlyDSL links


@pytest.mark.parametrize("present", [(), SDMA_FUNCTIONS[:1], SDMA_FUNCTIONS[1:]])
def test_raises_on_bitcode_without_sdma_functions(monkeypatch, tmp_path, present):
    path, _ = _stub_bitcode(monkeypatch, tmp_path, present)
    missing = [s for s in SDMA_FUNCTIONS if s not in present]
    with pytest.raises(RuntimeError) as exc:
        comm.sdma_bitcode()
    msg = str(exc.value)
    assert f"{path} lacks {', '.join(missing)}, which" in msg
    assert "ROCm/mori#786" in msg and "BUILD_CCO_SDMA" in msg
