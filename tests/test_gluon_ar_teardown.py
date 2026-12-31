# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A communicator's destroy() frees the IPC inboxes of the Gluon all-reduce.

Before, the inboxes stayed in all_reduce._POOLS after destroy(), so their IPCBuffers
were freed while the interpreter exited, after the free op was gone: every engine
shutdown at TP4 on gfx1250 printed one "Exception ignored in IPCBuffer.__del__"
traceback per inbox. No GPU or process group is needed: the pools and the group
calls are stubs.
"""

import pytest
import torch
import torch.distributed as dist

from aiter.dist.device_communicators.communicator_cuda import CudaCommunicator
from aiter.ops.triton.comms import all_reduce as gluon

GROUP = object()


class _Pool:
    _device = torch.device("cpu")

    def __init__(self, log):
        self.log = log

    def close_peer_buffers(self):
        self.log.append("close_peer_buffers")

    def close(self):
        self.log.append("close")


@pytest.fixture
def group(monkeypatch):
    """A live group: records the barriers; group["alive"] = False destroys it, and
    group["fail"] = n makes the next n barriers time out."""
    state = {"alive": True, "fail": 0, "initialized": True, "log": []}

    def get_rank(g):
        assert g is GROUP
        if not state["alive"]:
            raise ValueError(
                "Group is not registered, please create group with"
                " torch.distributed.new_group API"
            )
        return 1

    def monitored_barrier(g, timeout=None):
        assert g is GROUP and timeout is not None  # bounded
        state["log"].append("barrier")
        if state["fail"]:
            state["fail"] -= 1
            raise RuntimeError("Rank 0 failed to pass monitoredBarrier in 60000 ms")

    monkeypatch.setattr(dist, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(dist, "get_rank", get_rank)
    monkeypatch.setattr(dist, "monitored_barrier", monitored_barrier)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    return state


INBOXES = (0x1000, 0x2000, 0x3000, 0x4000)  # this rank's inbox is the second


def test_close_frees_the_inbox_of_this_rank_between_barriers(monkeypatch, group):
    log = group["log"]
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(log)})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["barrier", "close_peer_buffers", "barrier", "close"]
    assert gluon._POOLS == {}
    gluon.all_reduce_close(GROUP, INBOXES)  # a second call does nothing
    assert log == ["barrier", "close_peer_buffers", "barrier", "close"]


def test_close_after_the_group_is_gone_still_frees_and_does_not_raise(
    monkeypatch, group
):
    group["alive"] = False
    log = group["log"]
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(log)})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["close_peer_buffers", "close"]
    assert gluon._POOLS == {}


def test_close_frees_the_inbox_when_unmapping_a_peer_fails(monkeypatch, group):
    log = group["log"]
    pool = _Pool(log)

    def fail():
        raise RuntimeError("hipIpcCloseMemHandle failed: 1")

    pool.close_peer_buffers = fail
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: pool})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["barrier", "barrier", "close"]


def test_close_takes_the_second_barrier_when_the_first_one_fails(monkeypatch, group):
    """Every rank whose group lives takes both barriers, so a rank whose first
    barrier timed out stays in step with its peers."""
    group["fail"] = 1
    log = group["log"]
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(log)})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["barrier", "close_peer_buffers", "barrier", "close"]


def test_close_without_a_process_group_still_frees(monkeypatch, group):
    group["initialized"] = False
    log = group["log"]
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(log)})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["close_peer_buffers", "close"]
    assert gluon._POOLS == {}


def test_close_takes_the_barriers_when_the_sync_fails(monkeypatch, group):
    def fail(*args, **kwargs):
        raise RuntimeError("HIP error: an illegal memory access was encountered")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    log = group["log"]
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(log)})
    gluon.all_reduce_close(GROUP, INBOXES)
    assert log == ["barrier", "close_peer_buffers", "barrier", "close"]


def _communicator(owns):
    comm = CudaCommunicator.__new__(CudaCommunicator)
    comm.pynccl_comm = comm.qr_comm = comm.ca_comm = comm._all2all_manager = None
    comm._owns_comms = owns
    comm.cpu_group = GROUP
    calls = torch.zeros(3, dtype=torch.int32)
    comm.gluon_ar = (INBOXES, calls)
    comm.gluon_ar_plain = ((0x5000, 0x6000, 0x7000, 0x8000), calls)
    return comm


def test_destroy_frees_both_gluon_inboxes(monkeypatch, group):
    fused, plain = [], []
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(fused), 0x6000: _Pool(plain)})
    comm = _communicator(owns=True)
    comm.destroy()
    assert fused == ["close_peer_buffers", "close"]
    assert plain == ["close_peer_buffers", "close"]
    assert group["log"] == ["barrier"] * 4  # two for each set, on cpu_group
    assert gluon._POOLS == {}
    assert comm.gluon_ar is None and comm.gluon_ar_plain is None
    comm.destroy()  # a second destroy() does nothing
    assert group["log"] == ["barrier"] * 4


def test_destroy_of_a_borrowing_group_leaves_the_owner_s_inboxes(monkeypatch, group):
    """A reuse_from group shares the owner's inboxes: only the owner frees them."""
    fused, plain = [], []
    monkeypatch.setattr(gluon, "_POOLS", {0x2000: _Pool(fused), 0x6000: _Pool(plain)})
    comm = _communicator(owns=False)
    comm.destroy()
    assert fused == [] and plain == [] and group["log"] == []
    assert set(gluon._POOLS) == {0x2000, 0x6000}
    assert comm.gluon_ar is None and comm.gluon_ar_plain is None
