#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Cold-build one Torch and one torch-free HIP JIT module."""

import importlib
import os
import sys
import tempfile
from pathlib import Path

# ROCm 10.3's hipCUB and rocThrust headers need libhipcxx, which ships only
# under <rocm>/include/hipccl. Build one module through each JIT path.
MODULES = (
    ("module_attention", False),
    ("module_topk_plain", True),
)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    # Use the same build-only import as setup.py so a live GPU is unnecessary.
    sys.path.insert(0, str(root / "aiter"))
    arch = os.environ.setdefault("GPU_ARCHS", "gfx950")

    with tempfile.TemporaryDirectory(prefix="aiter-hipccl-smoke-") as jit_dir:
        os.environ["AITER_JIT_DIR"] = jit_dir
        core = importlib.import_module("jit.core")

        for module, torch_exclude in MODULES:
            args = core.get_args_of_build(module)
            if args["torch_exclude"] != torch_exclude:
                raise RuntimeError(f"{module}: expected torch_exclude={torch_exclude}")

            print(
                f"Building {module} on {arch} (torch_exclude={torch_exclude})",
                flush=True,
            )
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
                flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
            )

            artifact = Path(jit_dir) / f"{module}{core.JIT_LIB_EXT}"
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise RuntimeError(f"Build did not produce {artifact}")
            print(f"PASS {module}", flush=True)


if __name__ == "__main__":
    main()
