# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""The rank harness of the monokernel multi-rank tests; not a test itself.

``run_world(world_size, test, cases)`` runs ``test(world_size, *case)`` for every case on
every rank, one spawned process per GPU, and returns rank 0's results. ``test`` is a global
of the script that runs: a rank looks it up there by name, as a test under ``@benchmark()``
does not pickle. ``CTX`` holds the
rank's ``rank``, ``world_size``, ``device``, ``cpu_group`` (gloo) and ``bootstrapping``, an
array of per-rank flags that a rank sets while it bootstraps MORI. A world reruns, up to
three times, when no rank reports an error and every rank that died by a signal was
bootstrapping MORI, as in MORI's bootstrap port race; a death after that fails the run.
``mori_shmem`` initializes MORI shmem on every rank first, flagged as bootstrapping until it
is up. ``before``, a global of the script like ``test``, runs once on every rank before the
cases.
"""

from __future__ import annotations

import os
import queue
import socket
import sys
import time
import traceback
from multiprocessing import get_context
from types import SimpleNamespace

import torch
import torch.distributed as dist

import aiter

ATTEMPTS = 3

CTX = SimpleNamespace()


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def agree(failure, label):
    """Every rank raises if any failed: a call waits on every peer, so no rank may go on
    alone."""
    flags = torch.zeros(CTX.world_size, dtype=torch.int32)
    flags[CTX.rank] = failure is not None
    dist.all_reduce(flags, group=CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise RuntimeError(f"{label}: failed on rank(s) {failed}")


def _main_name(test):
    for name, value in vars(sys.modules["__main__"]).items():
        if value is test:
            return name
    raise ValueError(f"{test!r} is not a global of the script that runs")


def _run_rank(
    rank, world_size, port, test, before, cases, results, bootstrapping, mori_shmem
):
    main = sys.modules["__main__"]
    test = getattr(main, test)
    before = getattr(main, before) if before else None
    if mori_shmem:
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "12G")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if mori_shmem:
        import mori.shmem as ms
    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    CTX.rank, CTX.world_size, CTX.device = rank, world_size, device
    CTX.bootstrapping = bootstrapping
    try:
        CTX.cpu_group = dist.new_group(backend="gloo")
        if mori_shmem:
            torch._C._distributed_c10d._register_process_group("mori", CTX.cpu_group)
            ms.shmem_torch_process_group_init("mori")
            bootstrapping[rank] = 0
        rows = []
        with torch.inference_mode():
            if before is not None:
                before()
            for case in cases:
                rows.append(test(world_size, *case))
        results.put((rank, rows, None))
    except Exception:
        results.put((rank, None, traceback.format_exc()))
        raise
    finally:
        try:
            if mori_shmem:
                ms.shmem_finalize()
        finally:
            dist.destroy_process_group()


def _wait(procs, results, reports, grace=120):
    """Exit codes when the first rank failed (or all finished); the rest are killed after
    ``grace`` seconds, since they wait on the failed rank."""
    first = None
    failed_at = None
    while True:
        try:
            rank, rows, error = results.get(timeout=1)
            reports[rank] = (rows, error)
            continue
        except queue.Empty:
            pass
        codes = [proc.exitcode for proc in procs]
        if all(code is not None for code in codes):
            return first or codes
        if failed_at is None and any(code not in (None, 0) for code in codes):
            first, failed_at = codes, time.monotonic()
        if failed_at is not None and time.monotonic() - failed_at > grace:
            for proc in procs:
                if proc.exitcode is None:
                    proc.kill()
            for proc in procs:
                proc.join()
            return first


def run_world(world_size, test, cases, *, mori_shmem=False, before=None):
    if torch.cuda.device_count() < world_size:
        aiter.logger.warning(
            "requires %d GPUs, found %d; skipping",
            world_size,
            torch.cuda.device_count(),
        )
        return []
    name = _main_name(test)
    before_name = _main_name(before) if before is not None else None
    context = get_context("spawn")
    for attempt in range(1, ATTEMPTS + 1):
        results = context.Queue()
        # Shared memory rather than the queue, as a rank's last messages are lost when it
        # dies.
        bootstrapping = context.Array("b", [int(mori_shmem)] * world_size, lock=False)
        port = free_port()
        procs = [
            context.Process(
                target=_run_rank,
                args=(
                    rank,
                    world_size,
                    port,
                    name,
                    before_name,
                    cases,
                    results,
                    bootstrapping,
                    mori_shmem,
                ),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()
        reports = {}
        codes = _wait(procs, results, reports)
        if all(code == 0 for code in codes):
            return reports[0][0]
        errors = [error for _, error in reports.values() if error]
        died = [
            rank for rank, code in enumerate(codes) if code is not None and code < 0
        ]
        if errors or not died or not all(bootstrapping[rank] for rank in died):
            raise RuntimeError(
                f"world {world_size} failed, exit codes {codes}:\n" + "\n".join(errors)
            )
        aiter.logger.warning(
            "world %d attempt %d: rank(s) %s died by a signal while bootstrapping MORI "
            "(exit codes %s), likely its bootstrap port race; rerunning",
            world_size,
            attempt,
            died,
            codes,
        )
    raise RuntimeError(f"world {world_size}: ranks died in all {ATTEMPTS} attempts")


def env_refusal(variable, values, unsupported, needle):
    """Sets ``variable`` to each of ``values`` in turn and checks that ``unsupported()`` then
    gives a reason containing ``needle``; the variable is restored."""
    saved = os.environ.get(variable)
    try:
        for value in values:
            os.environ[variable] = value
            reason = unsupported()
            assert reason is not None and needle in reason, (variable, value, reason)
    finally:
        if saved is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = saved
