#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the FlyDSL MXFP6 MoE (``aiter.ops.flydsl.flydsl_mxfp6_moe``).

Each row of the tuned MXFP6 MoE config (``AITER_CONFIG_MXFP6_MOE``: by default
``aiter/configs/tuned_mxfp6_moe.csv`` and its ``model_configs/`` siblings) is
replayed through ``flydsl_mxfp6_moe`` itself on FakeTensors inside
:func:`aiter.aot.flydsl.dry_run.dry_run`. The op looks the row up and launches its
route, row-quant, stage-1 (with its row-padding copy where the row pads), stage-2
and combine kernels as at inference; each is compiled into the cache instead. A
row serves the call of exactly its token count, so one replay per row covers it;
calls of other shapes run the heuristic's kernels and compile at their first call.

aiter fixes some arch-dependent values at import (e.g. ``dtypes.fp8``), so like the
MoE replay this one runs in a process of its own, started with ``GPU_ARCHS`` naming
gfx950 and ``AITER_AOT_REPLAY=1``. It is skipped when ``GPU_ARCHS`` names targets
without gfx950.

Usage:
    # Every row of the tuned MXFP6 MoE config
    python -m aiter.aot.flydsl.mxfp6_moe

    # The rows of other tables, read as one table, as the runtime would
    python -m aiter.aot.flydsl.mxfp6_moe --csv /path/to/tuned_mxfp6_moe.csv

    # Check that a cache holds every kernel of the same rows (compiles nothing)
    python -m aiter.aot.flydsl.mxfp6_moe --check
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import torch

from aiter.aot.flydsl.common import (
    aot_target_archs,
    check_replay_process,
    replay_env,
    run_jobs_parallel,
)
from aiter_worker_limits import adopt_legacy_max_jobs

ARCH = "gfx950"
_ENV = "AITER_CONFIG_MXFP6_MOE"


def tuned_jobs() -> list[dict]:
    """One job per gfx950 row of the tuned config the runtime reads."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops.flydsl.mxfp6_moe.policy import load_tuned_configs

    rows = load_tuned_configs(AITER_CONFIGS.AITER_CONFIG_MXFP6_MOE_FILE)
    jobs = []
    for gfx, cu_num, tokens, hidden, inter, experts, topk, a_fmt, w_fmt in rows:
        if gfx != ARCH:
            continue
        jobs.append(
            {
                "kernel_name": (
                    f"mxfp6_moe_t{tokens}_d{hidden}_i{inter}_e{experts}_k{topk}"
                    f"_{a_fmt}_{w_fmt}"
                ),
                "cu_num": cu_num,
                "tokens": tokens,
                "model_dim": hidden,
                "inter_dim": inter,
                "experts": experts,
                "topk": topk,
                "a_fmt": a_fmt,
                "w_fmt": w_fmt,
            }
        )
    return jobs


def _weights(job: dict, device):
    """A prepared layer of the job's shape on empty buffers, as
    prepare_mxfp6_moe_weights lays it out."""
    from aiter.ops.flydsl.mxfp6_moe.op import Mxfp6MoeWeights, _layer_shapes

    E, H, I, a_fmt = job["experts"], job["model_dim"], job["inter_dim"], job["a_fmt"]
    shapes, bn1, bn2 = _layer_shapes(E, H, I, a_fmt)
    dtypes = (torch.uint8, torch.int32, torch.uint8, torch.int32)
    b1, s1, b2, s2 = (
        torch.empty(shape, dtype=dtype, device=device)
        for shape, dtype in zip(shapes, dtypes)
    )
    return Mxfp6MoeWeights(
        experts=E,
        model_dim=H,
        inter_dim=I,
        a_fmt=a_fmt,
        w_fmt=job["w_fmt"],
        w1_frags=b1,
        w1_scales=s1,
        w2_frags=b2,
        w2_scales=s2,
        slab_n1=bn1,
        slab_n2=bn2,
        w1_bytes=b1.nbytes + s1.nbytes,
        w2_bytes=b2.nbytes + s2.nbytes,
    )


def compile_one_config(**job):
    """Replay one row's call and leave its kernels in the cache."""
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl.mxfp6_moe import flydsl_mxfp6_moe

    result = {**job, "compile_time": None}
    started = time.time()
    try:
        with dry_run(ARCH, job["cu_num"]):
            device = torch.device("cuda")
            T, K, H = job["tokens"], job["topk"], job["model_dim"]
            flydsl_mxfp6_moe(
                torch.empty(T, H, dtype=torch.bfloat16, device=device),
                _weights(job, device),
                torch.empty(T, K, dtype=torch.float32, device=device),
                torch.empty(T, K, dtype=torch.int32, device=device),
            )
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    return result


def run(argv: list[str] | None = None) -> int:
    """Replay in a process of its own; returns its exit status."""
    targets = aot_target_archs()
    if targets and ARCH not in targets:
        print(
            f"[aiter] FlyDSL MXFP6 MoE replay: skipped, GPU_ARCHS omits {ARCH}",
            flush=True,
        )
        return 0
    command = [sys.executable, "-m", "aiter.aot.flydsl.mxfp6_moe", *(argv or [])]
    return subprocess.run(command, env=replay_env(ARCH), check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        nargs="+",
        help=f"tuned tables to replay, read as one table (sets {_ENV})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel the replay needs but the cache lacks",
    )
    args = parser.parse_args()
    if args.csv:
        os.environ[_ENV] = os.pathsep.join(os.path.abspath(p) for p in args.csv)
    if args.check:
        # Every launch the replay reaches must load from the cache instead of compiling.
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        raise SystemExit(run(sys.argv[1:]))
    check_replay_process(ARCH)
    results = run_jobs_parallel(compile_one_config, tuned_jobs())
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL MXFP6 MoE {'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
