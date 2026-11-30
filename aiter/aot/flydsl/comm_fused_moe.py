#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 A8W4 communication-fused MoE Stage2.

The deployment profiles are the runtime's own: every gfx950 shape and comm mode
(``ar``, ``rs``) that the tuned MoE CSV has ``comm_fused_configs`` for. Each job
creates that profile's runners with ``create_flydsl_comm_fused_runners``, as a
TP rank does, and runs every bucket once, so the runtime selects the configs
(including ``AITER_COMM_FUSED_WINDOW_MXFP8_FALLBACK``) and derives the launch
arguments itself. Inside :func:`aiter.aot.flydsl.dry_run.dry_run` the kernels
are compiled into the cache instead of launched.

Peer addresses reach the kernels at launch, as flat-VA bases, so no entry holds
a process's pointer. Peer memory and the mori communicator are faked: the
symmetric workspace is a FakeTensor and its registered window a fake flat base,
so no GPU, mori or process group is needed. There is one job per bucket.
Window and Direct take the rank at launch, so rank 0's job builds them for
every rank; the megakernel is specialized per rank, so each megakernel bucket
has a job per rank.

A bucket's runner reads the Stage2 A layout (``sorted_input``) from the name of
the ordinary Stage2 kernel, which is that bucket's ``kernelName2`` in the same
CSV; the replay passes it the same way. Each bucket also runs the missing-route
preparation that expert masks and custom routing enable.

Like the MoE replay, this one runs in a process of its own, started with
``GPU_ARCHS`` naming gfx950 and ``AITER_AOT_REPLAY=1``. It is skipped when
``GPU_ARCHS`` names targets without gfx950.

Usage:
    # Every profile the tuned CSV ships
    python -m aiter.aot.flydsl.comm_fused_moe

    # One mode, some buckets, some ranks
    python -m aiter.aot.flydsl.comm_fused_moe --comm rs --tokens 64 --ranks 0

    # Check that a cache holds every kernel of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.comm_fused_moe --check
"""

from __future__ import annotations

import argparse
import csv
import functools
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from aiter.aot.flydsl.common import (
    aot_target_archs,
    check_replay_process,
    replay_env,
    run_jobs_parallel,
)
from aiter_worker_limits import adopt_legacy_max_jobs

ARCH = "gfx950"
# The flat base the fake communicator registers every workspace at; kernels
# take it at launch, so its value is not compiled into an entry.
FAKE_FLAT_BASE = 1 << 46


def _shape_fields(shape) -> dict:
    """The ``create_flydsl_comm_fused_runners`` arguments and the device a
    tuned ``ShapeKey`` stands for."""
    return {
        "model_dim": shape.model_dim,
        "inter_dim": shape.inter_dim,
        "experts": shape.experts,
        "topk": shape.topk,
        "tp": shape.tp,
        "add_shared": shape.add_shared,
        "comm": shape.comm,
        "cu_num": shape.cu_num,
        "gpu_model": shape.gpu_model,
    }


def _stage2_kernels(shape, tokens) -> dict[int, tuple[str, ...]]:
    """The ordinary Stage2 kernel names of the CSV rows that tune ``shape``'s
    comm-fused buckets, by bucket (a bucket tuned twice may have two)."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops.flydsl import comm_fused_moe_host as host

    names = {}
    with open(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE, newline="") as file:
        for row in csv.DictReader(file):
            if shape.comm not in host._comm_configs(row):
                continue
            row_shape = (
                row["gfx"],
                int(row["cu_num"]),
                int(row["model_dim"]),
                int(row["inter_dim"]),
                int(row["expert"]),
                int(row["topk"]),
            )
            if row_shape != (
                shape.gfx,
                shape.cu_num,
                shape.model_dim,
                shape.inter_dim,
                shape.experts,
                shape.topk,
            ):
                continue
            token = int(float(row["token"]))
            if token in tokens:
                names.setdefault(token, set()).add(row["kernelName2"])
    return {token: tuple(sorted(found)) for token, found in names.items()}


def default_jobs(comms=None, tokens=None, ranks=None) -> list[dict]:
    """One job per (profile, bucket, rank). Rank 0 runs every bucket, every
    other rank only the megakernel buckets (the one kernel specialized per
    rank)."""
    from aiter.ops.flydsl import comm_fused_moe_host as host
    from aiter.ops.flydsl.kernels.comm_fused_moe.gfx950.a8w4.config import (
        MegakernelConfig,
    )

    jobs = []
    for shape, configs in sorted(host._winner_table().items(), key=repr):
        if shape.gfx != ARCH or (comms and shape.comm not in comms):
            continue
        buckets = sorted(m for m in configs if not tokens or m in tokens)
        kernels = _stage2_kernels(shape, buckets)
        for bucket in buckets:
            per_rank = isinstance(configs[bucket], MegakernelConfig)
            for rank in range(shape.tp if per_rank else 1):
                if ranks is not None and rank not in ranks:
                    continue
                jobs.append(
                    {
                        "kernel_name": (
                            f"comm_fused_moe_{shape.comm}_h{shape.model_dim}"
                            f"_i{shape.inter_dim}_e{shape.experts}_k{shape.topk}"
                            f"_tp{shape.tp}_{shape.gpu_model}_m{bucket}_r{rank}"
                        ),
                        **_shape_fields(shape),
                        "rank": rank,
                        "bucket": bucket,
                        "stage2_kernels": kernels.get(bucket, ("",)),
                    }
                )
    return jobs


@contextmanager
def _fake_peer_memory(host):
    """Peer-VMM allocations as FakeTensors and a communicator that registers
    each at ``FAKE_FLAT_BASE``."""

    def symmetric(device, size):
        allocated = host._symmetric_allocation_bytes(size)
        return torch.empty((allocated,), dtype=torch.uint8, device=device)

    def register(comm, _rank, tensors):
        return comm, (), tuple(FAKE_FLAT_BASE for _ in tensors)

    with (
        mock.patch.object(host, "is_flydsl_comm_fused_moe_available", lambda: True),
        mock.patch.object(host, "_symmetric", symmetric),
        mock.patch.object(host, "_create_communicator", lambda *_a: object()),
        mock.patch.object(host, "_register", register),
    ):
        yield


def _no_stage2(*_args, **_kwargs):
    """The ordinary Stage2 a Direct runner calls first: not this replay's."""


def _run_bucket(runner, kernel_name: str, device) -> None:
    """One call of ``runner`` with FakeTensor Stage2 operands; the kernels read
    only their addresses and the bucket's sizes."""
    config = runner.config
    shape = config.shape
    m, topk = config.m, shape.topk

    def empty(*size, dtype):
        return torch.empty(size, dtype=dtype, device=device)

    sorted_rows = m * topk + config.sort_block_m * shape.experts
    blocks = -(-sorted_rows // config.sort_block_m)
    stage2_args = (
        empty(m, topk, shape.inter_dim, dtype=torch.float8_e4m3fn),
        None,
        empty(shape.experts, shape.model_dim, shape.inter_dim // 2, dtype=torch.uint8),
        empty(sorted_rows, dtype=torch.int32),
        empty(blocks, dtype=torch.int32),
        empty(2, dtype=torch.int32),
        empty(m, shape.model_dim, dtype=torch.bfloat16),
        topk,
    )
    stage2_kwargs = {
        "a2_scale": empty(sorted_rows, shape.inter_dim // 32, dtype=torch.uint8),
        "w2_scale": empty(
            shape.experts * shape.model_dim, shape.inter_dim // 32, dtype=torch.uint8
        ),
        "block_m": config.sort_block_m,
        "sorted_weights": empty(sorted_rows, dtype=torch.float32),
    }
    shared = empty(config.output_rows, shape.model_dim, dtype=torch.bfloat16)
    if shape.add_shared:
        shared = runner.prepare_shared_partial(shared)
    kwargs = {}
    if runner.stage2_destination is None:
        kwargs["routes_may_be_missing"] = True
    if runner.requires_reuse_wait_before_stage2_write:
        runner.wait_for_stage2_destination_reuse()
        kwargs["reuse_waited_before_stage2_write"] = True
    runner(
        stage2_args=stage2_args,
        stage2_kwargs=stage2_kwargs,
        shared_partial=shared,
        ordinary_stage2=functools.partial(_no_stage2, kernelName=kernel_name),
        **kwargs,
    )


def compile_one_config(**job):
    """Build a profile's runners as one TP rank and run one bucket."""
    from aiter.aot.flydsl.dry_run import dry_run

    result = {**job, "compile_time": None}
    started = time.time()
    try:
        device = torch.device("cuda", 0)
        name = f"AMD Instinct {job['gpu_model'].upper()}"
        with dry_run(ARCH, job["cu_num"], name=name):
            from aiter.ops.flydsl import comm_fused_moe_host as host

            tp_group = SimpleNamespace(
                rank_in_group=job["rank"],
                world_size=job["tp"],
                device=device,
                barrier=lambda: None,
                broadcast_object=lambda value: value,
            )
            with _fake_peer_memory(host):
                runners = host.create_flydsl_comm_fused_runners(
                    tp_group=tp_group,
                    model_dim=job["model_dim"],
                    inter_dim=job["inter_dim"],
                    experts=job["experts"],
                    topk=job["topk"],
                    comm=job["comm"],
                    add_shared=job["add_shared"],
                )
                for kernel_name in job["stage2_kernels"]:
                    _run_bucket(runners[job["bucket"]], kernel_name, device)
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    return result


def run(argv: list[str] | None = None) -> int:
    """Replay in a process of its own; returns its exit status."""
    targets = aot_target_archs()
    if targets and ARCH not in targets:
        print(
            f"[aiter] FlyDSL comm-fused MoE replay: skipped, GPU_ARCHS omits {ARCH}",
            flush=True,
        )
        return 0
    command = [sys.executable, "-m", "aiter.aot.flydsl.comm_fused_moe", *(argv or [])]
    return subprocess.run(command, env=replay_env(ARCH), check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comm", nargs="+", choices=("ar", "rs"))
    parser.add_argument("--tokens", type=int, nargs="+", help="buckets to compile")
    parser.add_argument("--ranks", type=int, nargs="+", help="TP ranks to compile")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any kernel the replay needs but the cache lacks",
    )
    args = parser.parse_args()
    if args.check:
        # Every launch the replay reaches must load from the cache instead of compiling.
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        raise SystemExit(run(sys.argv[1:]))
    check_replay_process(ARCH)
    jobs = default_jobs(args.comm, args.tokens, args.ranks)
    results = run_jobs_parallel(compile_one_config, jobs)
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL comm-fused MoE "
        f"{'cache check' if args.check else 'replay'}: "
        f"{len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
