#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Record the environment that compiles aiter/jit/*.so, as JSON.

Run inside the build container after the build dependencies are installed
(aiter_wheel_build_deps.sh). aiter_build_input_hash.py hashes the result
together with the sources. Values that vary from run to run without
changing the compiled modules (runner, job count) are left out, so two
builds of the same inputs match.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Python packages the prebuild compiles against or runs while generating code
# (jinja2: code generators). Packages installed only to run aiter (triton,
# which setup.py may install during the build, einops, pyzmq) do not reach
# the compiled modules and are left out, so their releases keep the hash;
# prebuild code generation must not start depending on them.
PACKAGES = (
    "torch",
    "pybind11",
    "numpy",
    "pandas",
    "jinja2",
    "packaging",
    "setuptools",
)

# The whole environment is recorded: setup.py, aiter/jit, the code
# generators and the compilers read many variables (CC/CXX, *_HIP_CLANG_PATH,
# OPUS_*, HIP_KITTENS_DIR, PATH, ...). Left out are the ones that differ
# from run to run without changing the compiled modules, and GPU_ARCHS and
# PREBUILD_KERNELS: the caller compares the target lists, and a reused
# build packages with PREBUILD_KERNELS=0.
ENV_IGNORED = {
    "_",
    "AITER_CI_IMAGE",
    "AITER_CI_CHECK_CODEGEN",
    "AITER_CI_IMAGE_ID",
    "AITER_CI_PREBUILD_KERNELS",
    "AITER_CI_SKIP_BUILD_DEPS",
    "AITER_JIT_VERBOSE",
    "AITER_LOG_MORE",
    "AITER_LOG_TUNED_CONFIG",
    "AITER_PREBUILD_MAX_JOBS",
    "AITER_RUNNER_NAME",
    "AITER_SCCACHE_ROOT",
    "AITER_USE_SCCACHE",
    "AITER_SCCACHE_VERSION",
    "GPU_ARCHS",
    "HOME",
    "HOSTNAME",
    "LOGNAME",
    "MAX_JOBS",
    "OLDPWD",
    "PIP_CACHE_DIR",
    "PREBUILD_KERNELS",
    "PWD",
    "SCCACHE_CACHE_SIZE",
    "SCCACHE",
    "SCCACHE_DIR",
    "SCCACHE_ERROR_LOG",
    "SHLVL",
    "TERM",
    "USER",
}
ENV_IGNORED_PREFIXES = ("ACTIONS_", "GITHUB_", "RUNNER_")
# Proxies the Docker client injects from the runner's own configuration.
ENV_IGNORED |= {
    name
    for proto in ("http", "https", "ftp", "all", "no")
    for name in (f"{proto}_proxy", f"{proto.upper()}_PROXY")
}


def first_line(*cmd):
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, *cmd[1:]],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"error: {e}"
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return " | ".join(lines[:2]) if lines else ""


def rocm_version():
    root = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    for name in (".info/version", ".info/version-dev"):
        p = root / name
        if p.is_file():
            return p.read_text().strip()
    return None


def package_versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    try:
        import torch

        found["torch.git_version"] = getattr(torch.version, "git_version", None)
        found["torch.hip"] = getattr(torch.version, "hip", None)
        found["torch.cxx11_abi"] = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
    except Exception as e:  # noqa: BLE001  recorded, so it cannot match a good build
        found["torch.error"] = repr(e)
    return found


def build_env():
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ENV_IGNORED and not k.startswith(ENV_IGNORED_PREFIXES)
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", required=True, help="image reference")
    ap.add_argument("--image-id", required=True, help="docker image ID (sha256:...)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id):
        sys.exit(f"Not an image ID: {args.image_id!r}")
    try:
        os_release = Path("/etc/os-release").read_text()
        os_id = (
            dict(line.split("=", 1) for line in os_release.splitlines() if "=" in line)
            .get("PRETTY_NAME", "")
            .strip('"')
        )
    except OSError:
        os_id = None

    record = {
        "image": args.image,
        "image_id": args.image_id,
        "os": os_id,
        "libc": "-".join(platform.libc_ver()),
        "machine": platform.machine(),
        "python": sys.version,
        "packages": package_versions(),
        "rocm": rocm_version(),
        "hipcc": first_line("hipcc", "--version"),
        "amdclang": first_line(
            os.path.join(
                os.environ.get("ROCM_PATH") or "/opt/rocm", "llvm/bin/clang++"
            ),
            "--version",
        ),
        "gcc": first_line("g++", "--version"),
        "ld": first_line("ld", "--version"),
        "env": build_env(),
    }
    Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
