"""CPU checks for the persistent shared-expert worker budget."""

import pytest
import torch

from aiter.ops.flydsl.shared_expert import SharedExperts


@pytest.mark.parametrize("experts", [1, 2])
def test_gate_up_worker_budget(experts):
    shared = SharedExperts.__new__(SharedExperts)
    shared.output = torch.empty(experts, 64, 5120, device="meta")
    shared.a2 = torch.empty(experts, 64, 2304, device="meta")
    budget = 72 * experts
    baseline = shared.spec(1, 2)
    assert shared.spec(1, 2, workers=budget - 1) == baseline
    tile = shared.spec(1, 2, workers=budget)
    assert tile[3:5] == (64, 64)
    assert tile[0] == 0 and tile[-1] == experts
    shared.output = torch.empty(experts, 128, 5120, device="meta")
    assert shared.spec(1, 2, workers=1024) == baseline


@pytest.mark.parametrize("workers", [0, 63, 1024])
def test_shared_down_uses_occupancy_only(workers):
    shared = SharedExperts.__new__(SharedExperts)
    shared.output = torch.empty(1, 64, 5120, device="meta")
    shared.a2 = torch.empty(1, 64, 2304, device="meta")
    assert shared.spec(2, 4, workers=workers)[3:7] == (32, 32, 256, 3)
    assert shared.spec(2, 2, workers=workers)[3:7] == (64, 128, 256, 3)
