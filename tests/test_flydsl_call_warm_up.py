# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests of the FlyDSL call warm-up (aiter/aot/flydsl/call_warm_up.py,
call_signature.py, call_replay.py). No GPU and no replay process."""

import os


def test_what_a_replay_process_differs_in_is_not_recorded(monkeypatch):
    """A replay records the env its stamp holds under in the replay process,
    the parent compares it with its own: what replay_env sets, drops or
    makes aiter derive, and per-rank names, must not count, or every process
    of a multi-arch GPU_ARCHS replays again."""
    from aiter.aot.flydsl import aot_warm_up
    from aiter.aot.flydsl.common import replay_env

    for name, value in (
        ("GPU_ARCHS", "gfx942;gfx950"),
        ("AITER_GPU_ARCHS", "gfx942;gfx950"),
        ("RPDT_FILENAME", "/tmp/rank0.rpd"),
        ("AITER_TUNE_GEMM", "1"),
        ("AITER_AOT_IMPORT", "1"),
    ):
        monkeypatch.setenv(name, value)
    parent = dict(os.environ)
    child = replay_env("gfx950", 4)
    child["AITER_GPU_ARCHS"] = "gfx950"  # chip_info.get_gfx_list at import
    child["RPDT_FILENAME"] = "/tmp/rank1.rpd"
    differ = {n for n in set(parent) | set(child) if parent.get(n) != child.get(n)}
    assert {"GPU_ARCHS", "AITER_GPU_ARCHS", "RPDT_FILENAME"} <= differ

    with monkeypatch.context() as m:
        m.setattr(os, "environ", child)
        # As if the replayed sources named every one of them.
        recorded = aot_warm_up._host_env(differ, True)
    assert not set(recorded) & differ
    deps = {"sources": {}, "env": recorded, "tables": []}
    assert aot_warm_up.deps_changed(deps) is None
