# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""ROCm tool discovery shared by runtime probes and standalone build scripts."""

import importlib.util
import os
import shutil
import sys

IS_WINDOWS = sys.platform == "win32"

# ROCm tools are bare executables on Linux and .exe/.bat wrappers on Windows.
EXE_SUFFIXES = (".exe", ".bat", "") if IS_WINDOWS else ("",)


def _find_executable(directory: str, name: str) -> str | None:
    """Return `<directory>/<name>` with a platform-appropriate suffix, if present."""
    for suffix in EXE_SUFFIXES:
        candidate = os.path.join(directory, name + suffix)
        if os.path.isfile(candidate):
            return candidate
    return None


def executable_path(executable: str) -> str:
    """
    Return the path to the executable.

    Args:
        executable (str): The name of the executable.

    Returns:
        The path to the executable.
    """
    path = shutil.which(executable)
    if not path:
        home = _find_rocm_home()
        if home:
            path = _find_executable(os.path.join(home, "bin"), executable)
        if not path:
            # rocm-sdk-core (TheRock) carries the runtime tools (rocminfo,
            # hipconfig); _find_rocm_home() takes only rocm-sdk-devel as ROCM_HOME.
            core = _find_rocm_sdk_core()
            if core:
                path = _find_executable(os.path.join(core, "bin"), executable)
        assert (
            path is not None
        ), f"Could not find {executable} in PATH or ROCM_HOME({home})"
    # Keep symlinks: some tools pick their behavior from the name they are run
    # under. Debian and Ubuntu install /usr/bin/hipconfig as a symlink to hipcc,
    # and the resolved path would run `hipcc --version` instead.
    return os.path.abspath(path)


def _find_rocm_sdk_core() -> str | None:
    """Directory of the rocm-sdk-core runtime package (TheRock), if installed."""
    try:
        spec = importlib.util.find_spec("_rocm_sdk_core")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        return spec.submodule_search_locations[0]
    return None


def _find_rocm_home() -> str | None:
    """Find the ROCm install path."""
    # Guess #1
    rocm_home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
    if rocm_home is None:
        # Guess #2: rocm-sdk-devel pip package ships a self-contained ROCm
        # tree under site-packages/_rocm_sdk_devel/. Prefer this over a
        # hipcc-on-PATH lookup because the venv's bin/hipcc is a python
        # wrapper, not a real binary — realpath() can't recover the SDK
        # root from it.
        try:
            spec = importlib.util.find_spec("_rocm_sdk_devel")
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.submodule_search_locations:
            candidate = spec.submodule_search_locations[0]
            if _find_executable(os.path.join(candidate, "bin"), "hipconfig"):
                rocm_home = candidate
    if rocm_home is None:
        # Guess #3
        hipcc_path = shutil.which("hipcc")
        if hipcc_path is not None:
            rocm_home = os.path.dirname(os.path.dirname(os.path.realpath(hipcc_path)))
            # can be either <ROCM_HOME>/hip/bin/hipcc or <ROCM_HOME>/bin/hipcc
            if os.path.basename(rocm_home) == "hip":
                rocm_home = os.path.dirname(rocm_home)
        else:
            # Guess #4: default install location. The Windows HIP SDK
            # installer sets HIP_PATH to the versioned ROCm root.
            fallback_path = (
                os.environ.get("HIP_PATH", "") if IS_WINDOWS else "/opt/rocm"
            )
            if fallback_path and os.path.exists(fallback_path):
                rocm_home = fallback_path
    if rocm_home is None:
        print(
            f"No ROCm runtime is found, using ROCM_HOME='{rocm_home}'", file=sys.stderr
        )
    return rocm_home
