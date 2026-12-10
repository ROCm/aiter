# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gate of the FlyDSL call warm-up, on a real device: with
``AITER_FLYDSL_AOT_STRICT=1`` and empty caches, representative GEMM and
fused-MoE callers build nothing at a launch.

This is the test that runs the warm-up the way a model does: the public
entries on the GPU, the replay in its own process, the launches loading
what it built. It needs a gfx950 device (the callers' shapes are tuned for
it) and about a minute; elsewhere it is skipped.

CI: run it on a GPU runner with ``pytest -m flydsl_strict_gate tests``
(the marker selects it; no other test of ``tests/`` needs a device for the
warm-up). It must stay green for a change to the warm-up, to an entry, or
to the host code that picks kernels: a kernel a replay does not build shows
here as a ``StrictCompileError`` naming the kernel and the call.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

pytestmark = pytest.mark.flydsl_strict_gate

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CALLS = pathlib.Path(__file__).with_name("flydsl_strict_gate_calls.py")


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx950"


def _run(tmp_path, *args, **env):
    out = tmp_path / f"report{len(list(tmp_path.glob('report*')))}.json"
    environment = dict(os.environ)
    for name in list(environment):
        if (
            name.startswith(("AITER_FLYDSL_AOT_", "AITER_AOT_"))
            or name == "COMPILE_ONLY"
        ):
            del environment[name]
    paths = [str(_REPO_ROOT), *(p for p in sys.path if isinstance(p, str) and p)]
    environment.update(
        PYTHONPATH=os.pathsep.join(paths),
        AITER_FLYDSL_AOT_CACHE_DIR=str(tmp_path / "aot"),
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "jit"),
        AITER_FLYDSL_AOT_STRICT="1",
        **env,
    )
    proc = subprocess.run(
        [sys.executable, str(_CALLS), str(out), *args],
        env=environment,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=1500,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    return json.loads(out.read_text()), proc.stdout + proc.stderr


def _assert_nothing_built(report, log):
    assert not report["violations"], report["violations"]
    for name, row in report["callers"].items():
        assert not row["errors"], (name, row["errors"], log[-3000:])
        assert row["calls"] >= 20 and row["nonfinite"] == 0, (name, row)
        # In the process that launches: no trace, no compile, no AOT build.
        assert row["events"] == [], (name, row["events"], log[-3000:])
    assert "StrictCompileError" not in log


@pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 device")
def test_strict_mode_a_warmed_up_call_builds_nothing_at_a_launch(tmp_path):
    """Empty caches, strict mode: each caller's first call replays its
    signature (in a process of its own), and no call of it, at any token
    count, traces, compiles or builds in the process that launches. A
    second process finds the stamps and replays nothing."""
    report, log = _run(tmp_path)
    _assert_nothing_built(report, log)
    stamps = sorted((tmp_path / "aot").rglob("call-*.done"))
    assert len(stamps) >= len(report["callers"]), stamps
    logs = {p: p.stat().st_mtime_ns for p in (tmp_path / "aot").rglob("call-*.log")}
    again, log = _run(tmp_path)
    _assert_nothing_built(again, log)
    assert sorted((tmp_path / "aot").rglob("call-*.done")) == stamps
    assert logs == {
        p: p.stat().st_mtime_ns for p in (tmp_path / "aot").rglob("call-*.log")
    }
    for row in again["callers"].values():
        assert row["first_s"] < 3.0, row  # no replay to wait for


@pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 device")
def test_strict_mode_calls_warmed_up_before_serving_wait_for_no_replay(tmp_path):
    """A server warms its calls up while it starts
    (``call_warm_up.warm_up_calls``: one replay process for all of them,
    nothing launched): the first request then waits for no replay."""
    from aiter.ops.flydsl import aot_warm_up

    report, log = _run(tmp_path, "warm")
    assert [o for _, o in report["warm_up"]] == [aot_warm_up.WARMED_UP] * 3, report
    assert report["warm_up_events"] == []
    assert len(list((tmp_path / "aot").rglob("call-*.log"))) == 1  # one process
    _assert_nothing_built(report, log)
    for name, row in report["callers"].items():
        assert row["first_s"] < 3.0, (name, row)
