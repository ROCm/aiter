# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests: threads that call a FlyDSL launcher for the first time at once.

FlyDSL tracing is not thread-safe (a JitFunction and its KernelFunctions change
while traced, and the kernel being traced is a process-global), so
``_run_compiled`` must trace one launcher at a time, and only once.
"""

import threading
import time

import pytest

pytest.importorskip("flydsl.compiler")

from aiter.ops.flydsl.kernels import tensor_shim
from aiter.ops.flydsl.kernels.topk import topk_launch

_THREADS = 8


class _Launcher:
    """Stands in for a JitFunction: only ``_run_compiled``'s attributes."""


def _run_together(fn):
    barrier = threading.Barrier(_THREADS)
    errors = []

    def body(i):
        try:
            barrier.wait()
            fn(i)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=body, args=(i,)) for i in range(_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


@pytest.fixture
def traces(monkeypatch):
    """Replace compilation with a slow fake that records overlapping traces."""
    monkeypatch.setattr(tensor_shim.env.compile, "compile_only", False, raising=False)
    state = {"active": 0, "overlap": 0, "compiles": [], "launches": 0}
    lock = threading.Lock()

    def compile_and_run(exe, *args):
        with lock:
            state["active"] += 1
            state["overlap"] = max(state["overlap"], state["active"])
        time.sleep(0.02)  # the window a real trace leaves open
        with lock:
            state["active"] -= 1
            state["compiles"].append(exe)

        def cf(*_args):
            with lock:
                state["launches"] += 1

        return cf

    monkeypatch.setattr(tensor_shim, "_compile_and_run", compile_and_run)
    return state


@pytest.mark.parametrize("specialization_key", [None, ("k", 1)])
def test_one_launcher_is_compiled_once(traces, specialization_key):
    exe = _Launcher()
    _run_together(
        lambda _i: tensor_shim._run_compiled(exe, specialization_key=specialization_key)
    )
    assert traces["compiles"] == [exe]
    # The compiling call launches inside the compile; the rest dispatch.
    assert traces["launches"] == _THREADS - 1


def test_launchers_are_never_traced_at_once(traces):
    exes = [_Launcher() for _ in range(_THREADS)]
    _run_together(lambda i: tensor_shim._run_compiled(exes[i]))
    assert sorted(map(id, traces["compiles"])) == sorted(map(id, exes))
    assert traces["overlap"] == 1


def test_compiled_launcher_skips_the_lock(traces):
    exe = _Launcher()
    tensor_shim._run_compiled(exe)
    with tensor_shim._COMPILE_LOCK:
        # Another thread, a hit, must not wait for this one's compile.
        t = threading.Thread(target=tensor_shim._run_compiled, args=(exe,))
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()
    assert traces["launches"] == 1


def test_each_gpu_gets_its_own_topk_launcher():
    class Exe:
        def __init__(self):
            for name, fresh in topk_launch._PER_DEVICE_STATE.items():
                setattr(self, name, fresh())

    exe = Exe()
    got = [None] * _THREADS

    def first_call(i):
        got[i] = topk_launch._launcher_on(exe, i)

    _run_together(first_call)
    assert len({id(own) for own in got}) == _THREADS
    assert sum(own is exe for own in got) == 1
    assert all(topk_launch._launcher_on(exe, i) is got[i] for i in range(_THREADS))
