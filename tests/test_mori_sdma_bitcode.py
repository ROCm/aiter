# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""sdma_bitcode() refuses a MORI CCO bitcode without the SDMA functions the big-M kernel
links, and SdmaComm.commit() raises that on every rank. CPU only: MORI and the process
group are stubs."""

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


@pytest.mark.parametrize("mine", ["lacks x", ""], ids=["both_reject", "peer_rejects"])
def test_commit_checks_bitcode_on_every_rank(monkeypatch, mine):
    # rank 1 rejects the bitcode; rank 0 (here) rejects it too, or passes and must not
    # enter Communicator.init, a collective that rank 1 never joins
    def check():
        if mine:
            raise RuntimeError(mine)

    def gather(out, obj, group=None):
        out[:] = [obj, "RuntimeError: lacks y"]

    monkeypatch.setattr(comm, "sdma_bitcode", check)
    monkeypatch.setattr(comm.dist, "broadcast_object_list", lambda *a, **k: None)
    monkeypatch.setattr(comm.dist, "all_gather_object", gather)
    # commit() without __init__ (no MORI, no GPU); reaching Communicator.init would
    # fail on the namespace with a different error
    sd = comm.SdmaComm.__new__(comm.SdmaComm)
    sd.group, sd.rank, sd.world = None, 0, 2
    sd._comm_cls = types.SimpleNamespace(get_unique_id=lambda: None)
    bad = {1: "RuntimeError: lacks y"}
    if mine:
        bad = {0: f"RuntimeError: {mine}", **bad}
    with pytest.raises(RuntimeError) as exc:
        sd.commit()
    assert str(exc.value) == f"SdmaComm: MORI SDMA setup failed on ranks {bad}"
