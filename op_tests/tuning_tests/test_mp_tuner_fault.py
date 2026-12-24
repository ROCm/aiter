# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""
End-to-end mp_tuner behaviour when one candidate of a shape group fails:
only that candidate fails, for untyped and return_status callers alike.

Needs one GPU. An in-process fault is simulated by raising an AcceleratorError
for an illegal memory access, and a worker death by exiting the worker
process, so the pool takes its real fault-and-restart paths without corrupting
the device.

Run: HIP_VISIBLE_DEVICES=0 python3 -m unittest op_tests.tuning_tests.test_mp_tuner_fault -v
"""

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import psutil
import torch


def _make_inputs(device=None):
    return {"x": torch.ones(1024, device=device)}


def _boom_inputs(device=None):
    raise RuntimeError("boom before launch")


def _copy(x):
    return x.clone()


class AcceleratorError(RuntimeError):
    """Named like torch's, which is how a worker recognises a GPU fault."""


def _fault(x):
    raise AcceleratorError("HIP error: an illegal memory access was encountered")


def _die(x):
    os._exit(1)


_built = False


def _build_with_compiler(compile_stub):
    """Run the real decorated build_module in this tuner worker, with only the
    compiler replaced, and return the installed library's bytes."""
    from aiter.jit import core

    with tempfile.TemporaryDirectory(prefix="aiter-tuner-build-") as tmp:
        root = Path(tmp)
        name = "module_mp_tuner_timeout_test"
        with (
            patch.object(core, "bd_dir", str(root / "build")),
            patch.object(core, "get_user_jit_dir", return_value=str(root)),
            patch.object(core, "AITER_REBUILD", 0),
            patch.object(core, "_jit_compile", side_effect=compile_stub),
        ):
            core.build_module(
                md_name=name,
                srcs=[],
                flags_extra_cc=[],
                flags_extra_hip=[],
                blob_gen_cmd=[],
                extra_include=[],
                extra_ldflags=[],
                verbose=False,
                is_python_module=True,
                is_standalone=False,
                torch_exclude=True,
                third_party=[],
            )
        return (root / f"{name}{core.JIT_LIB_EXT}").read_bytes()


def _slow_build():
    from aiter.jit import core

    global _built
    if not _built:
        # Only the compiler is delayed/stubbed; losing the build observer must
        # make this candidate exceed TestSlowBuild's execution budget.
        def compile_stub(name, sources, *, build_directory, **kwargs):
            time.sleep(15)
            (Path(build_directory) / f"{name}{core.JIT_LIB_EXT}").write_bytes(
                b"stub library"
            )

        assert _build_with_compiler(compile_stub) == b"stub library"
        _built = True


def _compiler_pid_file(tuner_pid):
    """Where a stuck build in a worker of ``tuner_pid`` names its compiler."""
    return Path(tempfile.gettempdir()) / f"aiter-stuck-compiler-{tuner_pid}.pid"


def _stuck_build_copy(x):
    def compile_stub(name, sources, *, build_directory, **kwargs):
        compiler = subprocess.Popen(["sleep", "600"])
        _compiler_pid_file(os.getppid()).write_text(str(compiler.pid))
        compiler.wait()

    _build_with_compiler(compile_stub)
    return x.clone()


def _running(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _slow_build_copy(x):
    _slow_build()
    return x.clone()


def _hang_after_build(x):
    _slow_build()
    time.sleep(120)
    return x.clone()


def _die_during_build(x):
    from aiter.jit.core import _jit_build_scope

    with _jit_build_scope():
        os._exit(1)


SHAPE = ("shape-0",)
NEXT_SHAPE = ("shape-1",)


class _DeadlineExceeded(BaseException):
    """BaseException, so mp_tuner's polling loop cannot swallow it."""


@contextlib.contextmanager
def _deadline(seconds):
    def expire(signum, frame):
        raise _DeadlineExceeded(f"mp_tuner did not return within {seconds}s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _candidate(name, func, shape=SHAPE, gen_data=_make_inputs):
    # mp_tuner groups a shape's candidates by the first element of info.
    return (
        (shape, name),
        gen_data,
        (),
        func,
        (("x",),),
        {"num_warmup": 1, "num_iters": 3},
        _copy,
        (("x",),),
        {},
        None,
    )


class _FaultCase:
    """Run GROUP (plus NEXT, another shape) through mp_tuner and check that
    only FAILED candidates failed, with what each typed status says."""

    GROUP = ()
    NEXT = ()
    FAILED: ClassVar[dict] = {}
    TIMEOUT = 120
    BUILD_TIMEOUT = None  # mp_tuner's default
    DEADLINE = 300

    def _run(self, **kwargs):
        from aiter.utility.mp_tuner import mp_tuner

        if self.BUILD_TIMEOUT is not None:
            kwargs.setdefault("build_timeout", self.BUILD_TIMEOUT)
        groups = [group for group in (self.GROUP, self.NEXT) if group]
        with _deadline(self.DEADLINE):
            return mp_tuner(
                [task for group in groups for task in group],
                [(len(group), None) for group in groups],
                1,
                False,
                True,
                timeout=self.TIMEOUT,
                **kwargs,
            )

    def test_untyped_callers_lose_only_the_failed_candidate(self):
        results = self._run()
        names = [name for (_, name), *_ in self.GROUP + self.NEXT]
        self.assertEqual([name for (_, name), *_ in results], names)
        for (_, name), us, _err in results:
            with self.subTest(name=name):
                failed = name in self.FAILED
                self.assertEqual(math.isinf(us), failed, results)
                self.assertTrue(failed or us > 0, results)

    def test_typed_callers_get_a_status_per_candidate(self):
        results, statuses = self._run(return_status=True)
        self.assertEqual(len(statuses), len(results))
        for ((_, name), us, _err), (status, detail) in zip(results, statuses):
            with self.subTest(name=name):
                expected_status, detail_part = self.FAILED.get(name, ("ok", ""))
                self.assertEqual(status, expected_status, results)
                self.assertIn(detail_part, detail)
                self.assertEqual(math.isinf(us), name in self.FAILED, results)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFaultedShapeGroup(_FaultCase, unittest.TestCase):
    """An in-candidate GPU fault restarts the pool and the rest resume."""

    GROUP = (
        _candidate("fast", _copy),
        _candidate("faulting", _fault),
        _candidate("behind", _copy),
    )
    FAILED: ClassVar[dict] = {"faulting": ("crash", "illegal memory access")}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestWorkerDeath(_FaultCase, unittest.TestCase):
    """A candidate that kills its worker, with another shape queued behind it.

    The pool replaces the dead worker with a PID the GPU map does not know, so
    the queued shape can hit the stale map; it waits for the restart the death
    triggers. The dying candidate must be failed rather than resubmitted, or
    every restart kills the worker again. The timeout is far above the run
    time, so a pass shows the dead worker was detected rather than timed out.
    """

    TIMEOUT = 600
    GROUP = (
        _candidate("fast", _copy),
        _candidate("dying", _die),
        _candidate("behind", _copy),
    )
    NEXT = (_candidate("next", _copy, NEXT_SHAPE),)
    FAILED: ClassVar[dict] = {"dying": ("crash", "exited")}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPreLaunchFailure(_FaultCase, unittest.TestCase):
    """A candidate whose inputs fail to build, before worker() runs."""

    GROUP = (
        _candidate("fast", _copy),
        _candidate("prelaunch", _copy, gen_data=_boom_inputs),
        _candidate("behind", _copy),
    )
    FAILED: ClassVar[dict] = {"prelaunch": ("crash", "boom before launch")}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestSlowBuild(_FaultCase, unittest.TestCase):
    """A 15-second build survives a 10-second execution budget.

    Leave room for a fresh worker's GPU/profiler initialization, which is
    legitimately counted as execution time (and can exceed three seconds).
    """

    TIMEOUT = 10
    GROUP = (_candidate("building", _slow_build_copy), _candidate("behind", _copy))
    NEXT = (_candidate("next", _copy, NEXT_SHAPE),)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestExecutionTimeoutAfterBuild(_FaultCase, unittest.TestCase):
    """The first kernel call after a build still has a bounded execution time."""

    TIMEOUT = 10
    GROUP = (_candidate("hanging", _hang_after_build), _candidate("behind", _copy))
    FAILED: ClassVar[dict] = {"hanging": ("timeout", "exceeded 10s")}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestWorkerDeathDuringBuild(_FaultCase, unittest.TestCase):
    """A dead builder cannot be mistaken for a queued task with no deadline."""

    TIMEOUT = 600
    GROUP = (_candidate("dying", _die_during_build), _candidate("behind", _copy))
    FAILED: ClassVar[dict] = {"dying": ("crash", "exited")}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestStuckBuild(_FaultCase, unittest.TestCase):
    """A build past its limit fails only its candidate, and the compiler it
    started does not outlive the worker."""

    TIMEOUT = 10
    BUILD_TIMEOUT = 15
    GROUP = (_candidate("stuck", _stuck_build_copy), _candidate("behind", _copy))
    NEXT = (_candidate("next", _copy, NEXT_SHAPE),)
    FAILED: ClassVar[dict] = {"stuck": ("timeout", "JIT build exceeded 15s")}

    def _run(self, **kwargs):
        pid_file = _compiler_pid_file(os.getpid())
        pid_file.unlink(missing_ok=True)
        try:
            results = super()._run(**kwargs)
            compiler = int(pid_file.read_text())
        finally:
            pid_file.unlink(missing_ok=True)
        self.assertFalse(_running(compiler), "the stuck compiler outlived its build")
        return results


def _compiler_process(path):
    """Return only the exact subprocess recorded by this test."""
    pid, created = json.loads(path.read_text())
    try:
        process = psutil.Process(pid)
        if process.create_time() == created:
            return process
    except psutil.NoSuchProcess:
        pass
    return None


def _compiler_cleanup_work_group(
    gpu_map, fast_mode, err_ratio, in_data, tasks, verbose, policy, queue
):
    """Real worker/build lifecycle, with CPU-only candidates and compilers."""
    from aiter.utility import mp_tuner as tuner

    root, mode = in_data[1]
    root = Path(root)
    name = tasks[0][0][1]
    if name in ("trigger", "peer") and not (root / f"{name}.json").exists():

        def compile_stub(module_name, sources, *, build_directory, **kwargs):
            # Ninja starts non-console compiles in their own process group,
            # still inside the worker's session. The child joins its group
            # itself and reports back, so the test records it only afterwards.
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import os, time; os.setpgrp(); print(flush=True); time.sleep(120)",
                ],
                stdout=subprocess.PIPE,
            )
            child.stdout.readline()
            child.stdout.close()
            identity = [child.pid, psutil.Process(child.pid).create_time()]
            (root / f"{name}.json").write_text(json.dumps(identity))
            # Both workers must own a compiler before the first one fails.
            deadline = time.monotonic() + 30
            while len(list(root.glob("*.json"))) != 2:
                if time.monotonic() > deadline:
                    raise RuntimeError("peer compiler did not start")
                time.sleep(0.01)
            if name == "trigger" and mode == "fault":
                raise AcceleratorError("injected fault with a compiling peer")
            if name == "trigger" and mode == "death":
                os._exit(1)
            if name == "trigger" and mode == "interrupt":
                os.kill(os.getppid(), signal.SIGINT)
            child.wait()

        _build_with_compiler(compile_stub)

    # Check at resubmission, not just at test teardown: no old compiler may
    # write the build directory a resumed candidate is about to reuse.
    for path in root.glob("*.json"):
        compiler = _compiler_process(path)
        if compiler is not None and _running(compiler.pid):
            raise AssertionError("a previous pool's compiler survived resubmission")
    results = []
    for task in tasks:
        result = tuner._format_worker_result(task[0], 1.0, 0.0, "ok")
        queue.put(result)
        results.append(result)
    return results


@unittest.skipUnless(os.name == "posix", "POSIX worker process groups")
class TestPoolCompilerCleanup(unittest.TestCase):
    """Two real workers/build scopes, without GPU allocations or kernels."""

    def test_compiler_forked_after_process_snapshot(self):
        from aiter.utility import mp_tuner as tuner

        # Simulate Ninja starting a new process group *after* the first
        # snapshot, but before cleanup delivers the first kill.
        script = """
import os, sys, time
if sys.stdin.readline() and os.fork() == 0:
    os.setpgrp()
    print(os.getpid(), flush=True)
time.sleep(60)
"""
        with _deadline(15), subprocess.Popen(
            [sys.executable, "-c", script],
            start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as ninja:
            compiler = None
            process_iter = psutil.process_iter

            def snapshot():
                nonlocal compiler
                processes = list(process_iter())
                if compiler is None:
                    print("fork", file=ninja.stdin, flush=True)
                    compiler = psutil.Process(int(ninja.stdout.readline()))
                    self.assertEqual(os.getpgid(compiler.pid), compiler.pid)
                return iter(processes)

            try:
                with patch.object(psutil, "process_iter", snapshot):
                    tuner._kill_worker_sessions({ninja.pid})
                self.assertIsNotNone(compiler)
                self.assertFalse(_running(ninja.pid))
                self.assertFalse(_running(compiler.pid))
            finally:
                ninja.kill()
                if compiler is not None:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        compiler.kill()

    def test_restart_cleans_compilers_of_every_interrupted_worker(self):
        from aiter.utility import mp_tuner as tuner

        for mode in ("timeout", "fault", "death", "interrupt"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tasks = [
                    (("shape-a", "trigger"),),
                    (("shape-a", "after-trigger"),),
                    (("shape-b", "peer"),),
                    (("shape-b", "after-peer"),),
                ]
                data = [(2, (tmp, mode)), (2, (tmp, mode))]
                try:
                    with (
                        _deadline(90),
                        patch.object(tuner.torch.cuda, "device_count", return_value=2),
                        patch.object(tuner, "work_group", _compiler_cleanup_work_group),
                        (
                            self.assertRaises(KeyboardInterrupt)
                            if mode == "interrupt"
                            else contextlib.nullcontext()
                        ),
                    ):
                        results, statuses = tuner.mp_tuner(
                            tasks,
                            data,
                            2,
                            False,
                            True,
                            timeout=60,
                            build_timeout=5 if mode == "timeout" else 60,
                            return_status=True,
                        )
                    if mode != "interrupt":
                        self.assertEqual([r[0] for r in results], [t[0] for t in tasks])
                        expected = "timeout" if mode == "timeout" else "crash"
                        self.assertEqual(
                            [status for status, _ in statuses],
                            [expected, "ok", "ok", "ok"],
                        )
                    paths = list(Path(tmp).glob("*.json"))
                    self.assertEqual(len(paths), 2)
                    for path in paths:
                        compiler = _compiler_process(path)
                        self.assertTrue(compiler is None or not _running(compiler.pid))
                finally:
                    # A regression must fail without leaving its simulated
                    # compilers behind on the test runner.
                    for path in Path(tmp).glob("*.json"):
                        compiler = _compiler_process(path)
                        if compiler is not None:
                            with contextlib.suppress(psutil.NoSuchProcess):
                                compiler.kill()


if __name__ == "__main__":
    unittest.main(verbosity=2)
