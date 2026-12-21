# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""QSA host configuration and benchmark-input contracts; no kernel launches."""

import pytest
import torch
from conftest import requires_built_aiter

requires_built_aiter()

from aiter.ops.triton.attention import qsa_indexer as prep
from op_tests import qsa_indexer_test_utils as helpers
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
    _count_tensor_bytes,
)


def test_prep_config_is_cached_per_device(monkeypatch):
    resolutions, loads = [], []
    monkeypatch.setattr(prep, "get_gfx_runtime_for_device", lambda device: "gfx942")
    monkeypatch.setattr(prep, "get_cu_num_device", lambda index: 80)

    def resolve(*args, **kwargs):
        resolutions.append((args, kwargs))
        return "/qsa-config"

    def load(path):
        loads.append(path)
        return {"q_prep": {"TB": 8, "num_warps": 4}}

    monkeypatch.setattr(prep, "resolve_config_dir", resolve)
    monkeypatch.setattr(prep, "load_config_json", load)
    prep._config.cache_clear()
    try:
        first = prep._config(torch.device("cuda", 0))
        assert prep._config(torch.device("cuda", 0)) is first
        second = prep._config(torch.device("cuda", 1))
        assert prep._config(torch.device("cuda", 1)) is second
        assert first == second and first is not second
        assert (
            resolutions
            == [
                (
                    ("attention", "QSA_INDEXER_PREP"),
                    {"backend": "triton", "arch": "gfx942", "cu_num": 80},
                )
            ]
            * 2
        )
        assert loads == ["/qsa-config/DEFAULT.json"] * 2
    finally:
        prep._config.cache_clear()


@pytest.mark.parametrize("mode", ("prefill", "decode", "verify"))
def test_prep_pool_counts_only_compact_rotating_inputs(mode, monkeypatch):
    # Pool construction is host logic; only its default hardware probes need stubs.
    monkeypatch.setattr(
        RotatingBufferBench, "_default_target_rot_pool_sz_mb", staticmethod(lambda: 1)
    )
    monkeypatch.setattr(
        RotatingBufferBench, "_default_total_pool_sz_gb", staticmethod(lambda: 1)
    )
    source, rotating, fixed = helpers.make_prep_pool_generators(
        mode,
        7 if mode == "prefill" else 2,
        12003 if mode == "prefill" else 12000,
        3,
        torch.device("cpu"),
    )
    bencher = RotatingBufferBench.from_dict({"min_pool_len": 1, "max_pool_len": 3})
    pool = bencher.build_pool([rotating], [["inputs"]], [fixed], [["fixed"]])
    stores = pool[0]["fixed"]
    # Counting the mostly untouched caches as rotating would reduce this to one.
    assert _count_tensor_bytes(stores, set(), 0) > 2**20
    assert len(pool) == 3
    assert 3 * _count_tensor_bytes(pool[0]["inputs"], set(), 0) < 2**20
    for entry in pool:
        inputs = entry["inputs"]
        assert entry["fixed"] is stores
        assert not set(inputs) & set(stores)
        assert all(name in stores for name in (*helpers.STATE_NAMES, "cos_sin_cache"))
        for value in inputs.values():
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu"
                assert (
                    value.untyped_storage().nbytes()
                    == value.numel() * value.element_size()
                )
        assert torch.equal(inputs["write_locs"] == 0, source.inputs["write_locs"] == 0)
        if mode != "prefill":
            assert bool(
                (
                    inputs["group_locs"] // helpers.RING
                    == inputs["state_slots"][:, None] // helpers.RING
                ).all()
            )
    for name in ("qk", "q_out"):
        assert len({entry["inputs"][name].data_ptr() for entry in pool}) == len(pool)
    slots = torch.cat([entry["inputs"]["state_slots"] for entry in pool])
    live = slots[slots >= helpers.RING]
    assert live.unique().numel() == live.numel()
    assert not torch.equal(
        pool[0]["inputs"]["positions"], pool[1]["inputs"]["positions"]
    )
