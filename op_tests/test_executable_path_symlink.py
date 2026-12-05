# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""executable_path() keeps symlinks.

Debian and Ubuntu install /usr/bin/hipconfig as a symlink to hipcc, and hipcc
picks its behavior from the name it is run under. Resolving the symlink ran
`hipcc --version`, whose first line is "HIP version: ...", and importing aiter
failed while parsing ROCM_VERSION.
"""

import importlib.util
import os
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

# A stand-in for Debian's hipcc: the output depends on argv[0], as with the real tool.
FAKE_HIPCC = """#!/bin/sh
if [ "${0##*/}" = hipconfig ]; then
    echo "7.1.52801-9999"
else
    echo "HIP version: 7.1.52801-9999"
    echo "clang version 21.1.8"
fi
"""


def _load_cpp_extension():
    # Load the real build utility without importing AITER's GPU operators.
    utils = pathlib.Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"
    spec = importlib.util.spec_from_file_location(
        "_test_cpp_extension_symlink", utils / "cpp_extension.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(utils), *sys.path]), patch.dict(
        os.environ, {"ROCM_HOME": "/test-rocm"}
    ), patch("shutil.which", return_value="/test-rocm/bin/hipconfig"), patch(
        "subprocess.check_output", return_value="7.15.0"
    ):
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(sys.platform == "win32", "uses a POSIX shell script and a symlink")
class ExecutablePathSymlinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpp_extension = _load_cpp_extension()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bin = pathlib.Path(tmp.name) / "bin"
        self.bin.mkdir()
        hipcc = self.bin / "hipcc"
        hipcc.write_text(FAKE_HIPCC)
        hipcc.chmod(hipcc.stat().st_mode | stat.S_IXUSR)
        (self.bin / "hipconfig").symlink_to("hipcc")
        env = patch.dict(os.environ, {"PATH": str(self.bin)})
        env.start()
        self.addCleanup(env.stop)

    def test_executable_path_keeps_the_symlink_name(self):
        path = self.cpp_extension.executable_path("hipconfig")
        self.assertEqual(path, str(self.bin / "hipconfig"))

    def test_hip_version_from_a_symlinked_hipconfig(self):
        version = self.cpp_extension.get_hip_version()
        self.assertEqual(version.strip(), "7.1.52801-9999")
        # The same parse that runs at import time.
        self.assertEqual(tuple(int(v) for v in version.split(".")[:2]), (7, 1))


if __name__ == "__main__":
    unittest.main()
