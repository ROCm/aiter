#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the FlyDSL all-reduce engines.

Each job is one rank of one platform ``(arch, link, world_size)`` that the
all-reduce policy has a row for. It builds the runtime's own engines for that
rank, as the communicators do at init, and lets their own preloads load every
binary the policy routes to them:

* the exact plain one-shot (``OneShotAllReduce``, built by
  ``CustomAllreduce``), over its whole policy window;
* the quantized plain mesh and ring (``FlyDSLQuickAllReduce``, INT4);
* the exact and the quantized fused AR+RMSNorm (``FlyDSLAllReduceRMSNorm``) at
  every width with a fused ladder of its own, plus ``--hidden``;
* the pull AR+Gemma RMSNorm (``FlyDSLPullAllReduceRMSNorm``) where the fused
  policy has a pull window.

The one-shot, mesh and ring binaries are specialised to the rank, so every
rank is a job of its own. Inside :func:`aiter.aot.flydsl.dry_run.dry_run` the
binaries are compiled into the cache instead of launched. The process group
and HIP IPC (inbox allocation, handle exchange, peer pointers) are stand-ins
that answer fake addresses, so no GPU or process group is needed.

The engines swallow a build failure into a warning and decline, as they must
at runtime; here any warning from aiter during a job fails it.

aiter fixes some arch-dependent values at import, so each arch replays in a
process of its own, started with ``GPU_ARCHS`` naming it and
``AITER_AOT_REPLAY=1``. An arch that ``GPU_ARCHS`` omits is skipped.

Usage:
    # Every rank of every platform the policy has
    python -m aiter.aot.flydsl.allreduce

    # One rank of one platform
    python -m aiter.aot.flydsl.allreduce --arch gfx950 --link xgmi \\
        --world-size 2 --rank 0

    # Check that a cache holds every binary of the same jobs (compiles nothing)
    python -m aiter.aot.flydsl.allreduce --arch gfx950 --check

    # A device with another CU count than the arch's default (e.g. MI308X):
    # entries are per CU count
    python -m aiter.aot.flydsl.allreduce --arch gfx942 --num-cu 80
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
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

# The default CU count of each arch's deployment device (MI300X, MI355X);
# ``--num-cu`` replays another. The two-shot schedules clamp their grid to the
# residency it allows, and entries are per CU count.
NUM_CU = {"gfx942": 304, "gfx950": 256}
DEVICE_NAME = {"gfx942": "AMD Instinct MI300X", "gfx950": "AMD Instinct MI355X"}

# Fake addresses of the IPC allocations and opened peer handles: page-aligned,
# above the FakeTensor range of the dry run.
_FAKE_IPC_BASE = 1 << 46
_FAKE_IPC_STRIDE = 1 << 32


def platforms() -> list[tuple[str, str, int]]:
    """``(arch, link, world_size)`` of every policy row, sorted."""
    from aiter.ops.flydsl import allreduce_policy as policy

    keys = set(policy._POLICY_BY_KEY) | set(policy._FUSED_POLICY_BY_KEY)
    return sorted(
        key
        for key in keys
        if key[0] in policy.SUPPORTED_ARCHS
        and key[2] in policy.SUPPORTED_WORLDS
        and key[:2] not in policy.NOT_SUPPORTED_PLATFORMS
    )


@contextmanager
def _fake_world(rank: int, world_size: int, link: str):
    """A gloo-like single-node group of *world_size* in which this process is
    *rank*, HIP IPC that answers fake addresses, and *link* as the host's."""
    import torch.distributed as dist

    from aiter.dist import parallel_state
    from aiter.dist.device_communicators import flydsl_backends as backends
    from aiter.ops.flydsl import allreduce_policy as policy
    from aiter.ops.flydsl.ipc_heap import IpcHeap

    addresses = itertools.count(_FAKE_IPC_BASE, _FAKE_IPC_STRIDE)

    def fake_address(*_args, **_kwargs) -> int:
        return next(addresses)

    def all_gather_object(objects, obj, group=None):
        objects[:] = [obj] * world_size

    hip = SimpleNamespace(hipMemGetAddressRange=SimpleNamespace())
    patches = (
        # Every rank holds the same verdict. The votes index their reduced
        # tensor, which a FakeTensor answers with no value.
        (
            backends,
            "vote_on_digest",
            lambda digest, *_a, **_k: digest != backends._POLICY_DECLINED,
        ),
        (backends, "all_ranks_agree", lambda ok, *_a, **_k: bool(ok)),
        (dist, "get_world_size", lambda group=None: world_size),
        (dist, "get_rank", lambda group=None: rank),
        (dist, "get_backend", lambda group=None: "gloo"),
        # Every rank holds the same values, so a reduction leaves them alone.
        (dist, "all_reduce", lambda *_a, **_k: None),
        (dist, "all_gather_object", all_gather_object),
        (parallel_state, "in_the_same_node_as", lambda *_a, **_k: [True] * world_size),
        (policy, "detect_link", lambda: link),
        (IpcHeap, "_load_hip", lambda: hip),
        (IpcHeap, "alloc", fake_address),
        (IpcHeap, "alloc_uncached", fake_address),
        (IpcHeap, "open_mem_handle", fake_address),
        (IpcHeap, "get_mem_handle_bytes", lambda ptr: ptr.to_bytes(64, "little")),
        (IpcHeap, "copy_host_to_device", lambda *_a, **_k: None),
        (IpcHeap, "free_device_mem", lambda *_a, **_k: None),
        (IpcHeap, "close_mem_handle", lambda *_a, **_k: None),
        (
            IpcHeap,
            "gather_object_list_via_broadcast",
            lambda _group, shard: [shard] * world_size,
        ),
    )
    env = {"AITER_FLY_AR": "1", "AITER_FLY_AR_PULL": "1", policy.LINK_ENV: link}
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ, env))
        for owner, attribute, value in patches:
            stack.enter_context(mock.patch.object(owner, attribute, value))
        yield


class _Warnings(logging.Handler):
    """The WARNING and above records aiter logs: an engine that declines on a
    build failure says so only there."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record):
        self.records.append(self.format(record))


def _build_engines(job: dict, device) -> list:
    """Build every engine of *job*'s rank, as the communicators do."""
    from aiter.dist.device_communicators.flydsl_backends import (
        FlyDSLAllReduceRMSNorm,
        FlyDSLPullAllReduceRMSNorm,
        FlyDSLQuickAllReduce,
    )
    from aiter.ops.flydsl import allreduce_policy as policy
    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduce

    group = object()
    engines = []
    arch, link, world_size = job["arch"], job["link"], job["world_size"]
    try:
        family = policy.resolve_family_policy(
            world_size=world_size, arch=arch, link=link
        )
    except policy.NoPolicyError:
        family = None
    window = (
        None
        if family is None
        else family.window(policy.AllReduceAlgorithm.OneShot, quantized=False)
    )
    if window is not None:
        # CustomAllreduce routes it a part of this window at most.
        oneshot = OneShotAllReduce(
            group=group,
            device=device,
            rank=job["rank"],
            world_size=world_size,
            max_bytes=window.inclusive_range()[1],
            link=link,
        )
        engines.append(oneshot)
        oneshot.preload(payload_range=window.inclusive_range())
    engines.append(FlyDSLQuickAllReduce(group, device, quantization="INT4"))
    hiddens = tuple(
        sorted(
            set(job["hiddens"])
            | set(
                policy.fused_ladder_hiddens(world_size=world_size, link=link, arch=arch)
            )
        )
    )
    for quantized in (False, True):
        rms = FlyDSLAllReduceRMSNorm(
            group, device, quantized=quantized, hiddens=hiddens
        )
        engines.append(rms)
        if rms._failed:
            raise RuntimeError(f"{rms._tag} failed at {sorted(rms._failed)}")
    engines.append(FlyDSLPullAllReduceRMSNorm(group, device))
    return engines


def compile_one_config(**job):
    """Build one rank's engines and leave their binaries in the cache."""
    from aiter.aot.flydsl.dry_run import dry_run

    result = {**job, "compile_time": None}
    started = time.time()
    warnings = _Warnings()
    logger = logging.getLogger("aiter")
    logger.addHandler(warnings)
    engines = []
    try:
        device = torch.device("cuda", 0)
        arch = job["arch"]
        with (
            dry_run(arch, job["num_cu"], name=DEVICE_NAME[arch]),
            _fake_world(job["rank"], job["world_size"], job["link"]),
        ):
            try:
                engines = _build_engines(job, device)
            finally:
                for engine in engines:
                    engine.close()
        if warnings.records:
            raise RuntimeError("; ".join(warnings.records))
        result["compile_time"] = time.time() - started
    except Exception as error:  # noqa: BLE001
        print(f"  [FAIL] {job['kernel_name']}: {type(error).__name__}: {error}")
    finally:
        logger.removeHandler(warnings)
    return result


def default_jobs(
    *,
    arch: str,
    links=None,
    world_sizes=None,
    ranks=None,
    hiddens=(),
    num_cu=None,
) -> list[dict]:
    num_cu = num_cu or NUM_CU[arch]
    jobs = []
    for job_arch, link, world_size in platforms():
        if job_arch != arch or (links and link not in links):
            continue
        if world_sizes and world_size not in world_sizes:
            continue
        for rank in range(world_size):
            if ranks is not None and rank not in ranks:
                continue
            jobs.append(
                {
                    "kernel_name": f"allreduce_{arch}_{link}_tp{world_size}_r{rank}",
                    "arch": arch,
                    "link": link,
                    "world_size": world_size,
                    "rank": rank,
                    "hiddens": tuple(hiddens),
                    "num_cu": num_cu,
                }
            )
    return jobs


def run(argv: list[str] | None = None) -> int:
    """Replay each arch in a process of its own; returns the number of archs
    that failed."""
    argv = list(argv or [])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--arch", nargs="+", default=sorted(NUM_CU))
    archs, rest = parser.parse_known_args(argv)
    targets = aot_target_archs()
    failed = 0
    for arch in archs.arch:
        if targets and arch not in targets:
            print(
                f"[aiter] FlyDSL all-reduce replay: skipped {arch}, GPU_ARCHS omits it",
                flush=True,
            )
            continue
        command = [
            sys.executable,
            "-m",
            "aiter.aot.flydsl.allreduce",
            "--arch",
            arch,
            *rest,
        ]
        status = subprocess.run(command, env=replay_env(arch), check=False)
        failed += status.returncode != 0
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", nargs="+", choices=sorted(NUM_CU))
    parser.add_argument("--link", nargs="+", choices=("pcie", "xgmi"))
    parser.add_argument("--world-size", type=int, nargs="+")
    parser.add_argument("--rank", type=int, nargs="+")
    parser.add_argument(
        "--num-cu",
        type=int,
        help="CU count of the device to build for (default: the arch's, see NUM_CU)",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=[],
        help="fused widths to build besides the ones with a fused ladder",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compile nothing; fail on any binary the replay needs but the cache lacks",
    )
    args = parser.parse_args()
    if args.check:
        # Every launch the replay reaches must load from the cache instead of compiling.
        os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        raise SystemExit(1 if run(sys.argv[1:]) else 0)
    if not args.arch or len(args.arch) != 1:
        raise SystemExit("a replay process takes exactly one --arch")
    arch = args.arch[0]
    check_replay_process(arch)
    jobs = default_jobs(
        arch=arch,
        links=args.link,
        world_sizes=args.world_size,
        ranks=args.rank,
        hiddens=args.hidden,
        num_cu=args.num_cu,
    )
    results = run_jobs_parallel(compile_one_config, jobs)
    failed = sum(result["compile_time"] is None for result in results)
    print(
        f"[aiter] FlyDSL all-reduce {'cache check' if args.check else 'replay'} "
        f"({arch}): {len(results) - failed} ok, {failed} failed",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
