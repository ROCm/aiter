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


@pytest.mark.parametrize("window", (1, 2, 3, 4))
@pytest.mark.parametrize("capture", (False, True), ids=("eager", "graph"))
def test_prefill_to_decode_unused_ring(window, capture):
    device = helpers._gpu()
    _, prefill = helpers.make_prep_inputs("prefill", 4, 4, device)
    cache = prefill["cos_sin_cache"]
    # Invalid ring positions read the NaN guard rows if compression is not skipped.
    # Keep backing storage behind the view so a regression cannot fault the GPU.
    guarded = torch.full((256, 64), float("nan"), dtype=cache.dtype, device=device)
    guarded[: cache.shape[0]].copy_(cache)
    prefill["cos_sin_cache"] = guarded[: cache.shape[0]]
    prefill["key_state"][helpers.RING :].fill_(float("nan"))
    prefill["rope_state"][helpers.RING :].fill_(128)
    qsa_indexer_prefill_prep(**prefill)
    assert bool((prefill["rope_state"][helpers.RING :] == 128).all())

    source = helpers.decode_case((5,), device, window=window, context=64)
    for name in (
        *helpers.STATE_NAMES,
        "cos_sin_cache",
        "axis_map",
        "q_weight",
        "k_weight",
        "q_eps",
        "k_eps",
    ):
        source.inputs[name] = prefill[name]
    source.inputs["compressed"][0].fill_(7)
    source.state = helpers.clone_state(
        {name: source.inputs[name] for name in helpers.STATE_NAMES}
    )
    inputs = {name: source.inputs[name] for name in (*helpers._SHARED, "group_locs")}
    q = torch.empty((window, 4, 128), dtype=torch.bfloat16, device=device)
    stats = torch.empty((window, 256, 2), dtype=torch.int32, device=device)

    def call():
        return qsa_indexer_decode_prep(
            **inputs, verify=window > 1, q_out=q, stats_out=stats
        )

    graph = None
    if capture:
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        helpers.reset_state(source)
    oracle_state = source.state
    # Complete the next groups and wrap the ring without resetting live state.
    for length in range(5, 13, window):
        if length != 5:
            helpers.decode_step(source, (length,))
        q.fill_(float("nan"))
        stats.zero_()
        expected = helpers.reference_prep(inputs, oracle_state, decode=True)
        graph.replay() if graph is not None else call()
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
    if graph is not None:
        torch.cuda.synchronize(device)
        graph.reset()


@pytest.mark.parametrize("mode", ("prefill", "decode", "verify"))
@pytest.mark.parametrize("capture", (False, True), ids=("eager", "graph"))
def test_prep_rotating_pool(mode, capture):
    from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
        RotatingBufferBench,
    )

    device = helpers._gpu()
    source, rotating, fixed = helpers.make_prep_pool_generators(
        mode, 8 if mode == "prefill" else 3, 64, 3, device
    )
    bencher = RotatingBufferBench.from_dict(
        {"min_pool_len": 3, "max_pool_len": 3, "target_rot_pool_sz_mb": 1}
    )
    pool = bencher.build_pool([rotating], [["inputs"]], [fixed], [["fixed"]])
    stores = pool[0]["fixed"]
    assert len(pool) == 3
    for entry in pool:
        assert entry["fixed"] is stores
        assert not set(entry["inputs"]) & set(stores)
        assert all(name in stores for name in (*helpers.STATE_NAMES, "cos_sin_cache"))
    slots = torch.cat([entry["inputs"]["state_slots"] for entry in pool])
    live = slots[slots >= helpers.RING]
    assert live.unique().numel() == live.numel()
    assert not torch.equal(
        pool[0]["inputs"]["positions"], pool[1]["inputs"]["positions"]
    )
    op = qsa_indexer_prefill_prep if mode == "prefill" else qsa_indexer_decode_prep

    def call():
        for entry in pool:
            op(**entry["fixed"], **entry["inputs"])

    graph = None
    if capture:
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
    for replay in range(2):
        for index, entry in enumerate(pool):
            entry["inputs"]["qk"].mul_(0.75 + (index + replay) / 8)
            entry["inputs"]["q_out"].fill_(float("nan"))
        state = helpers.clone_state(
            {name: stores[name] for name in helpers.STATE_NAMES}
        )
        expected = []
        for entry in pool:
            result = helpers.reference_prep(
                {**source.inputs, **stores, **entry["inputs"]},
                state,
                decode=mode != "prefill",
            )
            expected.append(result.q)
            state = result.state
        graph.replay() if graph is not None else call()
        for entry, wanted in zip(pool, expected):
            torch.testing.assert_close(entry["inputs"]["q_out"], wanted, rtol=0, atol=0)
        for name in helpers.STATE_NAMES:
            first = 1 if name == "compressed" else helpers.RING
            torch.testing.assert_close(
                stores[name][first:], state[name][first:], rtol=0, atol=0
            )


def test_prep_rejects_cpu_metadata_before_state_writes():
    device = helpers._gpu()
    source, inputs = helpers.make_prep_inputs("decode", 2, 12, device)
    inputs["group_locs"] = torch.zeros((2, 4), dtype=torch.int32, device="cpu")
    before = helpers.clone_state(source.state)
    with pytest.raises(ValueError, match="same GPU"):
        qsa_indexer_decode_prep(**inputs)
    for name in helpers.STATE_NAMES:
        assert torch.equal(source.inputs[name], before[name])


def test_prep_reuses_device_config(monkeypatch):
    from aiter.ops.triton.attention import qsa_indexer as prep

    device = helpers._gpu()
    source, inputs = helpers.make_prep_inputs("decode", 2, 12000, device)
    expected = helpers.reference_prep(source.inputs, source.state, decode=True)
    resolve = prep.resolve_config_dir
    requests = []

    def counted(*args, **kwargs):
        requests.append(kwargs)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(prep, "resolve_config_dir", counted)
    prep._config.cache_clear()
    try:
        for _ in range(2):
            q = qsa_indexer_decode_prep(**inputs)
            torch.testing.assert_close(q, expected.q, rtol=0, atol=0)
        assert len(requests) == 1
        assert requests[0]["arch"] == "gfx942"
        assert requests[0]["cu_num"] == prep.get_cu_num_device(device.index)
    finally:
        prep._config.cache_clear()
