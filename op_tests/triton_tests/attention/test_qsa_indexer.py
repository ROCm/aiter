# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""QSA preparation: explicit Q outputs, cache writes and two-stage compression."""

import pytest
import torch

from aiter.ops.triton.attention.qsa_indexer import (
    qsa_indexer_decode_prep,
    qsa_indexer_prefill_prep,
)
from op_tests import qsa_indexer_test_utils as helpers


@pytest.mark.parametrize("length,extend", ((7, 7), (2177, 129), (262148, 128)))
def test_prefill_preparation(length, extend):
    device = helpers._gpu()
    source, inputs = helpers.make_prep_inputs("prefill", extend, length, device)
    expected = helpers.reference_prep(source.inputs, source.state)
    q_out = torch.full_like(expected.q, float("nan"))
    stats = torch.zeros((source.rows, 2), dtype=torch.int32, device=device)
    q, actual_stats = qsa_indexer_prefill_prep(**inputs, q_out=q_out, stats_out=stats)
    assert q is q_out and actual_stats is stats
    torch.testing.assert_close(q, expected.q, rtol=0, atol=0)
    helpers.assert_state(source, expected)
    assert bool((stats == -1).all())


@pytest.mark.parametrize("mode", ("decode", "verify"))
@pytest.mark.parametrize("stats_enabled", (False, True))
def test_decode_preparation(mode, stats_enabled):
    device = helpers._gpu()
    source, inputs = helpers.make_prep_inputs(mode, 3, 12000, device)
    expected = helpers.reference_prep(source.inputs, source.state, decode=True)
    q_out = torch.full_like(expected.q, float("nan"))
    stats = (
        torch.zeros((source.rows, 256, 2), dtype=torch.int32, device=device)
        if stats_enabled
        else None
    )
    q = qsa_indexer_decode_prep(**inputs, q_out=q_out, stats_out=stats)
    assert q is q_out
    torch.testing.assert_close(q, expected.q, rtol=0, atol=0)
    helpers.assert_state(source, expected)
    if stats is not None:
        assert bool((stats == -1).all())


@pytest.mark.parametrize("window", helpers.PENDING_RING_WINDOWS)
def test_prefill_to_decode_unused_ring(window):
    device = helpers._gpu()
    prefill, source = helpers.make_poisoned_ring_transition(window, device)
    prefill_inputs = {
        name: prefill.inputs[name]
        for name in (*helpers._SHARED, "member_rows", "rope_matrix")
    }
    qsa_indexer_prefill_prep(**prefill_inputs)
    assert bool((source.inputs["rope_state"][helpers.RING :] == 128).all())
    source.inputs["compressed"][0].fill_(7)
    oracle_state = helpers.clone_state(
        {name: source.inputs[name] for name in helpers.STATE_NAMES}
    )
    inputs = {name: source.inputs[name] for name in (*helpers._SHARED, "group_locs")}
    q = torch.empty((window, 4, 128), dtype=torch.bfloat16, device=device)
    stats = torch.empty((window, 256, 2), dtype=torch.int32, device=device)
    # Complete the next groups and wrap the ring without resetting live state.
    for length in range(5, 13, window):
        if length != 5:
            helpers.decode_step(source, (length,))
        q.fill_(float("nan"))
        stats.zero_()
        expected = helpers.reference_prep(inputs, oracle_state, decode=True)
        qsa_indexer_decode_prep(**inputs, verify=window > 1, q_out=q, stats_out=stats)
        torch.testing.assert_close(q, expected.q, rtol=0, atol=0)
        assert bool((stats == -1).all())
        for name in helpers.STATE_NAMES:
            # Check untouched poison bits and dump slot 0 as well as live writes.
            torch.testing.assert_close(
                source.inputs[name].view(torch.uint8),
                expected.state[name].view(torch.uint8),
                rtol=0,
                atol=0,
                msg=name,
            )
        oracle_state = expected.state
