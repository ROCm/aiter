# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for run_with_exec_timeout."""

import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from op_tests.tuning_tests.exec_timeout import run_with_exec_timeout


class TestExecTimeout(unittest.TestCase):
    def _fake_ninja(self, tmp, seconds):
        path = os.path.join(tmp, "ninja")
        with open(path, "w") as f:
            f.write(f"#!/bin/sh\nsleep {seconds}\n")
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        return path

    def test_returns_output(self):
        r = run_with_exec_timeout(
            [sys.executable, "-c", "import sys;print('o');print('e',file=sys.stderr)"],
            timeout=10,
            poll_interval=0.05,
        )
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "o\n", "e\n"))

    def test_execution_over_limit_times_out(self):
        t0 = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            run_with_exec_timeout(
                [sys.executable, "-c", "import time;print('x',flush=True);time.sleep(30)"],
                timeout=1,
                poll_interval=0.05,
            )
        self.assertLess(time.monotonic() - t0, 10)
        self.assertIn("x", ctx.exception.output)

    def test_build_time_is_not_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            ninja = self._fake_ninja(tmp, 4)
            code = f"import subprocess;subprocess.run([{ninja!r}]);print('built')"
            r = run_with_exec_timeout(
                [sys.executable, "-c", code], timeout=1, poll_interval=0.05
            )
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "built"))

    def test_execution_after_build_still_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ninja = self._fake_ninja(tmp, 1)
            code = (
                f"import subprocess,time;subprocess.run([{ninja!r}]);time.sleep(30)"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_with_exec_timeout(
                    [sys.executable, "-c", code], timeout=2, poll_interval=0.05
                )

    def test_stuck_build_hits_build_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            ninja = self._fake_ninja(tmp, 30)
            code = f"import subprocess;subprocess.run([{ninja!r}])"
            t0 = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                run_with_exec_timeout(
                    [sys.executable, "-c", code],
                    timeout=100,
                    build_timeout=2,
                    poll_interval=0.05,
                )
            self.assertLess(time.monotonic() - t0, 15)


if __name__ == "__main__":
    unittest.main()
