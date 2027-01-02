# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Build the CK tuner modules that test_tune_pipeline needs, on every CPU.

A tuner builds a missing module inside a worker limited to one compile job.
The largest of these modules then takes hours, longer than the CI job.

    python3 -m op_tests.tuning_tests.prebuild_tuner_modules [module ...]
"""

import os
import sys
import time

MODULES = (
    "module_gemm_a8w8_bpreshuffle_cktile_tune",
    "module_gemm_a8w8_tune",
    "module_gemm_a8w8_bpreshuffle_tune",
    "module_batched_gemm_a8w8_tune",
    "module_batched_gemm_bf16_tune",
)


def build(name):
    """Build ``name`` as its first use would; False if it is already built."""
    from aiter.jit import core

    if os.path.exists(os.path.join(core.get_user_jit_dir(), f"{name}.so")):
        return False
    args = core.get_args_of_build(name)
    core.build_module(
        name,
        args["srcs"],
        args["flags_extra_cc"],
        args["flags_extra_hip"],
        args["blob_gen_cmd"],
        args["extra_include"],
        args["extra_ldflags"],
        args["verbose"],
        args["is_python_module"],
        args["is_standalone"],
        args["torch_exclude"],
        args.get("third_party", []),
        flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
    )
    return True


def main(names):
    from aiter_worker_limits import get_compile_worker_count

    print(f"compile jobs: {get_compile_worker_count()}", flush=True)
    for name in names:
        start = time.monotonic()
        built = build(name)
        state = f"built in {time.monotonic() - start:.0f}s" if built else "present"
        print(f"{name}: {state}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or MODULES)
