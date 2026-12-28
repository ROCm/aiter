#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check the sccache HIP clang driver path against hipcc append flags."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


SENTINEL = "AITER_HIPCC_COMPILE_FLAGS_APPEND_SELFTEST"


def run(cmd, *, env=None, cwd=None, check=True):
    print("+ " + " ".join(shlex.quote(str(c)) for c in cmd))
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    if result.stdout:
        print(result.stdout)
    if check and result.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {result.returncode}")
    return result


def first_arch() -> str:
    archs = [a.strip() for a in os.environ.get("GPU_ARCHS", "").split(";") if a.strip()]
    if not archs:
        raise RuntimeError("GPU_ARCHS must name at least one target arch")
    return archs[0]


def rocm_home() -> Path:
    return Path(os.environ.get("ROCM_PATH") or "/opt/rocm")


def rocm_clang(rocm: Path) -> str:
    for path in (rocm / "bin" / "amdclang++", rocm / "llvm" / "bin" / "clang++"):
        if path.exists():
            return str(path)
    raise RuntimeError(f"Could not find ROCm clang under {rocm}")


def main() -> int:
    hipcc = shutil.which("hipcc")
    if not hipcc:
        raise RuntimeError("hipcc was not found in PATH")

    rocm = rocm_home()
    clang = rocm_clang(rocm)
    arch = first_arch()
    append_flags = shlex.split(os.environ.get("HIPCC_COMPILE_FLAGS_APPEND", ""))
    if not any(flag == f"-D{SENTINEL}=1" for flag in append_flags):
        raise RuntimeError(
            f"HIPCC_COMPILE_FLAGS_APPEND must include -D{SENTINEL}=1"
        )

    source = f"""
#include <hip/hip_runtime.h>
#ifndef {SENTINEL}
#error "{SENTINEL} was not propagated"
#endif
extern "C" __global__ void aiter_hipcc_driver_selftest_kernel() {{}}
"""

    with tempfile.TemporaryDirectory(prefix="aiter-hipcc-driver-") as tmp:
        tmpdir = Path(tmp)
        src = tmpdir / "selftest.cu"
        src.write_text(source)

        compile_tail = [f"--offload-arch={arch}", "-c", str(src)]
        hipcc_env = dict(os.environ)
        run(
            [hipcc, "-x", "hip", *compile_tail, "-o", str(tmpdir / "hipcc.o")],
            env=hipcc_env,
        )

        direct = [
            clang,
            "-x",
            "hip",
            f"--rocm-path={rocm}",
            *append_flags,
            *compile_tail,
            "-o",
            str(tmpdir / "amdclang.o"),
        ]
        run(direct)

        # Print the driver expansions for reviewer/debug visibility. These are
        # informational: the compile probes above are the fail-closed checks.
        run(
            [
                hipcc,
                "-###",
                "-x",
                "hip",
                *compile_tail,
                "-o",
                str(tmpdir / "hipcc.dryrun.o"),
            ],
            env=hipcc_env,
            check=False,
        )
        run(
            [
                clang,
                "-###",
                "-x",
                "hip",
                f"--rocm-path={rocm}",
                *append_flags,
                *compile_tail,
                "-o",
                str(tmpdir / "amdclang.dryrun.o"),
            ],
            check=False,
        )

    print(f"hipcc and direct ROCm clang accepted {arch} with HIPCC_COMPILE_FLAGS_APPEND")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"::error::{exc}", file=sys.stderr)
        raise SystemExit(1)
