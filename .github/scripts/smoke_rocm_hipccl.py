#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cold-build one Torch and one torch-free HIP JIT module."""

import importlib
import os
import sys
import tempfile
from pathlib import Path

# ROCm 10.3's hipCUB headers need libhipcxx, which ships only under
# <rocm>/include/hipccl. ROCm/aiter#8864 added that directory to
# include_paths(), fixing the torch build path. But jit/utils/cpp_extension.py's
# _jit_compile only calls include_paths() inside `if not torch_exclude:`, so
# torch_exclude=True modules still hit this failure on ROCm 10.3. Tracked in
# ROCm/aiter#9039 until the torch_exclude path gets the same include fix.
KNOWN_HIPCCL_GAP_SIGNATURE = ("hipcub", "libhipcxx")

MODULES = (
    ("module_attention", False, None),
    ("module_topk_plain", True, KNOWN_HIPCCL_GAP_SIGNATURE),
)


def _full_error_text(error: BaseException) -> str:
    """Text of an exception plus its __cause__/__context__ chain.

    core.build_module's raise_build_error() re-wraps the real compiler
    error in a short RuntimeError ("build [name] ... failed") via
    `raise ... from error`, so the diagnostic text (e.g. the hipcub
    "libhipcxx could not be found" line) only lives on the chained
    __cause__, not on str(error) itself.
    """
    parts = []
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(str(current))
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    # Use the same build-only import as setup.py so a live GPU is unnecessary.
    sys.path.insert(0, str(root / "aiter"))
    arch = os.environ.setdefault("GPU_ARCHS", "gfx950")

    with tempfile.TemporaryDirectory(prefix="aiter-hipccl-smoke-") as jit_dir:
        os.environ["AITER_JIT_DIR"] = jit_dir
        core = importlib.import_module("jit.core")

        for module, torch_exclude, known_gap_signature in MODULES:
            args = core.get_args_of_build(module)
            if args["torch_exclude"] != torch_exclude:
                raise RuntimeError(f"{module}: expected torch_exclude={torch_exclude}")

            print(
                f"Building {module} on {arch} (torch_exclude={torch_exclude})",
                flush=True,
            )
            try:
                core.build_module(
                    md_name=module,
                    srcs=args["srcs"],
                    flags_extra_cc=args["flags_extra_cc"],
                    flags_extra_hip=args["flags_extra_hip"],
                    blob_gen_cmd=args["blob_gen_cmd"],
                    extra_include=args["extra_include"],
                    extra_ldflags=args["extra_ldflags"],
                    verbose=args["verbose"],
                    is_python_module=args["is_python_module"],
                    is_standalone=args["is_standalone"],
                    torch_exclude=args["torch_exclude"],
                    third_party=args["third_party"],
                    hipify=args.get("hipify", False),
                    flags_extra_hip_per_source=args.get(
                        "flags_extra_hip_per_source", {}
                    ),
                )

                artifact = Path(jit_dir) / f"{module}{core.JIT_LIB_EXT}"
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise RuntimeError(f"Build did not produce {artifact}")
            except Exception as error:
                error_text = _full_error_text(error)
                if known_gap_signature and all(
                    s.lower() in error_text.lower() for s in known_gap_signature
                ):
                    print(
                        f"XFAIL {module}: matches the known, still-open hipccl "
                        "gap (torch_exclude path never gets the ROCm/aiter#8864 "
                        "include fix) -- not a new regression. First matching "
                        "line from the compiler:",
                        flush=True,
                    )
                    lines = error_text.splitlines()
                    diagnostic_line = next(
                        (
                            line
                            for line in lines
                            if all(
                                s.lower() in line.lower() for s in known_gap_signature
                            )
                        ),
                        next(
                            (line for line in lines if "error" in line.lower()),
                            error_text.strip().splitlines()[0],
                        ),
                    )
                    print(diagnostic_line.strip(), flush=True)
                    continue
                # Not the tracked gap: either an unrelated build break, or a
                # module we didn't expect to fail at all. Surface the real
                # error instead of masking it.
                raise

            if known_gap_signature:
                print(
                    f"PASS {module} -- the known hipccl gap for the "
                    "torch_exclude path appears fixed; remove the xfail "
                    "signature for this module in KNOWN_HIPCCL_GAP_SIGNATURE "
                    "and close out ROCm/aiter#9039's tracked gap",
                    flush=True,
                )
            else:
                print(f"PASS {module}", flush=True)


if __name__ == "__main__":
    main()
