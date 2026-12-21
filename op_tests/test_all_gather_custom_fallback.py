# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`GroupCoordinator.all_gather(use_custom=True)` falls back to the regular all-gather.

The custom communicator is disabled on a cross-node group (or absent, or has no kernel for the
group size). The custom path must then not be entered; before, it asserted.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

ps = pytest.importorskip("aiter.dist.parallel_state")


class _FakeCa:
    def __init__(self, disabled, has_kernel=True):
        self.disabled = disabled
        self._has_kernel = has_kernel

    def _has_gather_scatter_kernel(self):
        return self._has_kernel


class _FakeNccl:
    """Stands in for pynccl: every rank's input is the input itself."""

    def __init__(self):
        self.calls = 0

    def all_gather(self, out, inp):
        self.calls += 1
        out.copy_(inp.repeat((out.shape[0] // inp.shape[0],) + (1,) * (inp.dim() - 1)))


def _group(monkeypatch, ca_comm, world_size=2):
    group = object.__new__(ps.GroupCoordinator)
    group.world_size = world_size
    group.unique_name = "fake"
    group.device_communicator = SimpleNamespace(ca_comm=ca_comm)
    nccl = _FakeNccl()
    group._pynccl_comm = lambda dtype: nccl
    custom_calls = []

    def _outplace(input_, group_name, dim=0):
        custom_calls.append(dim)
        return input_

    monkeypatch.setattr(ps, "outplace_all_gather", _outplace, raising=False)
    return group, nccl, custom_calls


@pytest.mark.parametrize(
    "ca_comm",
    [None, _FakeCa(disabled=True), _FakeCa(disabled=False, has_kernel=False)],
    ids=["absent", "disabled", "no_kernel"],
)
@pytest.mark.parametrize("dim", [0, -1])
def test_unusable_custom_communicator_uses_the_regular_all_gather(
    monkeypatch, ca_comm, dim
):
    group, nccl, custom_calls = _group(monkeypatch, ca_comm)
    x = torch.arange(32, dtype=torch.float32).view(4, 8)

    out = group.all_gather(x, use_custom=True, dim=dim)

    assert custom_calls == []
    assert nccl.calls == 1
    expected = torch.cat([x, x], dim=dim)
    assert torch.equal(out, expected)


def test_usable_custom_communicator_is_still_used(monkeypatch):
    group, nccl, custom_calls = _group(monkeypatch, _FakeCa(disabled=False))
    x = torch.zeros(4, 8, dtype=torch.float32)

    group.all_gather(x, use_custom=True, dim=0)

    assert custom_calls == [0]
    assert nccl.calls == 0


def test_use_custom_false_never_looks_at_the_custom_communicator(monkeypatch):
    group, nccl, custom_calls = _group(monkeypatch, _FakeCa(disabled=False))
    x = torch.zeros(4, 8, dtype=torch.float32)

    group.all_gather(x, use_custom=False, dim=0)

    assert custom_calls == []
    assert nccl.calls == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
