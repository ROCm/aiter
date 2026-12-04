# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the AOT entries of a tuned shape the first time a process meets it.

``AITER_FLYDSL_AOT_WARM_UP=1`` turns it on. An op's tuned-config lookup then
calls :func:`warm_up` with its replay module (``aiter.aot.flydsl.gemm``), the
table it reads and the shape it looks up: N, K and the table's other key
columns (a weight dtype, a scale block, bias, the output dtype). The first
call for a shape runs that module's replay of the table's rows of the shape,
at every tuned M, for this GPU's arch and CU count, in a process of its own::

    python -m aiter.aot.flydsl.gemm --arch <gfx> --csv <table> --entries-only \\
        --only cu_num=<cu> n=<N> k=<K> ...

and waits for it. The replay runs the op's own host code on FakeTensors under
``COMPILE_ONLY`` with the GPUs hidden, so it finds the kernels of the shape
as the runtime picks them, and builds their entries in this process's AOT
cache directory (``FlyDSLAotCache``). This process never enters
``COMPILE_ONLY`` and launches nothing for it; its launches then load the
entries. The shape's first call therefore pays for every M at once, instead
of each M's first request paying for its own.

Only the shape that is looked up: by default the runtime reads the merged
table of every model, most of whose shapes a process never meets.

``--entries-only`` builds what a build's replay of the table builds: each
row at its tuned M, and every kernel the runtime switches to at an M below
it (a padded-M lookup that finds another row or none, a heuristic's size
class). Those M are told apart by the AOT entries they request, which takes
the host code but no trace, and a kernel that is built is not traced again.
It also visits the M that rows of other backends serve, which a build's
replay has no job for: the runtime falls back to a FlyDSL kernel where such
a row's kernel does not take the M a lookup padded up to it.

A stamp in the cache directory records a shape that was warmed up, under the
toolchain fingerprint and a hash of the table, of the aiter sources a replay
runs and of the variables the AOT caches declare: another process, or a later
run, skips it until one of them changes. Processes take one file lock per
cache directory, so ranks that start together run one replay at a time: a
shape is replayed by one of them, and the others go on as soon as its stamp
is there. The replay runs beside a process that
serves, so it does not take a build's worker budget: half of the CPUs, at
most 64 workers (``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count).

Nothing here raises: a replay that fails or times out
(``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` seconds, default 1800) logs a warning
naming its log file and leaves a ``.failed`` file beside the stamp, so that
no rank or later run repeats it until the file is removed or the stamp's
inputs change; launches build what they miss. A prebuild, a replay
process and a process that may not build at run time
(``AITER_FLYDSL_AOT_RUNTIME_BUILD=0``, the tuners) do not warm up.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger("aiter")

ENV = "AITER_FLYDSL_AOT_WARM_UP"
_TIMEOUT_ENV = "AITER_FLYDSL_AOT_WARM_UP_TIMEOUT"
_JOBS_ENV = "AITER_FLYDSL_AOT_WARM_UP_JOBS"
# Worker processes of a warm-up's replay, unless ``_JOBS_ENV`` names another
# count: half of the CPUs, and no more than this. A shape has some tens of
# kernels, so more would idle: its replay is a few seconds of starting and
# then as long as its slowest kernel takes to build.
_MAX_WORKERS = 64
# How often a process that waits for another's replay looks for its stamp.
_LOCK_POLL_SECONDS = 0.2
# ``python -c _RUNNER <aiter's parent directory> <module> <arguments>``: the
# module's command line, with that directory first on ``sys.path``.
_RUNNER = (
    "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
    "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)"
)

_done: set = set()
_lock = threading.Lock()


def _unlock_in_child() -> None:
    """A fork while another thread warms up (a replay takes seconds to
    minutes) copies the lock held, and the thread that would release it is
    not in the child."""
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_unlock_in_child)


def _timeout() -> float:
    """Seconds a replay may take; a value that is no number is the default."""
    try:
        return float(os.environ[_TIMEOUT_ENV])
    except (KeyError, ValueError):
        return 1800.0


def _workers() -> int:
    """Worker processes of a warm-up's replay. A build's replay takes every
    CPU it may; this one runs beside the process that waits for it, the other
    ranks loading their weights and whatever else the host serves, so it
    takes half of the CPUs this process may use, at most ``_MAX_WORKERS``. ``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count;
    ``AITER_MAX_JOBS``, where it is lower, still bounds it."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on this platform
        cpus = os.cpu_count() or 1
    workers = min(_MAX_WORKERS, cpus // 2)
    for name, bound in ((_JOBS_ENV, False), ("AITER_MAX_JOBS", True)):
        try:
            value = int(os.environ[name])
        except (KeyError, ValueError):
            continue
        if value > 0:
            workers = min(workers, value) if bound else value
    return max(1, workers)


def enabled() -> bool:
    return (
        os.environ.get(ENV) == "1"
        and os.environ.get("AITER_FLYDSL_AOT_RUNTIME_BUILD") != "0"
        and os.environ.get("AITER_FLYDSL_AOT_CACHE", "1").strip() != "0"
        and os.environ.get("AITER_AOT_REPLAY") != "1"
    )


@functools.cache
def _sources_digest() -> str:
    """Hash of the aiter sources a replay runs: the ops and their host code
    (which picks the kernels), the replays, and the arch and tuned-table
    helpers."""
    from .aot_cache import _hash_tree

    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[2]
    for part in ("ops", "aot/flydsl", "jit/utils"):
        _hash_tree(h, root / part, ("*.py",), contents=True)
    h.update((root / "tuned_gemm.py").read_bytes())
    return h.hexdigest()


def _declared_env() -> list:
    """The variables the AOT caches declare with their values: an entry is
    filed under them, so another value of one leaves a warmed table cold."""
    from aiter.aot.flydsl.sources import AOT_CACHES, COMMON_ENV

    names = set(COMMON_ENV)
    for cache in AOT_CACHES.values():
        names.update(cache.get("env", ()))
    return [(n, os.environ.get(n)) for n in sorted(names) if "(" not in n]


def _stamp(module_name: str, csv_path: str, target: list[str]) -> Path:
    from .aot_cache import cache_root, fingerprint

    ident = (module_name, target, _sources_digest(), _declared_env())
    h = hashlib.sha256(repr(ident).encode())
    with open(csv_path, "rb") as f:
        h.update(f.read())
    return cache_root() / fingerprint() / "warm_up" / f"{h.hexdigest()[:24]}.done"


def warm_up(module_name: str, csv_path: str, gfx=None, cu_num=None, **cells) -> bool:
    """Build the AOT entries of the rows of ``csv_path`` that have ``cells``
    (the shape a lookup asks for: ``n``, ``k`` and the table's other key
    columns), for the arch ``gfx`` and CU count ``cu_num`` (the current GPU's
    by default; module doc), once per process and shape. ``module_name`` is
    the replay module of the table. Returns whether the shape is settled for
    this process: warmed up, found warmed up or failed, or the warm-up is
    off. False under ``COMPILE_ONLY``, where a later call may still warm it
    up."""
    if not enabled():
        return True
    shape = tuple(sorted((name, str(value)) for name, value in cells.items()))
    key = (module_name, csv_path, gfx, cu_num, shape)
    if key in _done:
        return True
    with _lock:  # a thread that meets a shape being warmed up waits for it
        if key in _done:
            return True
        try:
            settled = _warm_up(module_name, csv_path, gfx, cu_num, shape)
        except Exception as error:  # noqa: BLE001  launches build what they miss
            logger.warning(
                f"FlyDSL AOT warm-up of {dict(shape)} in {csv_path} failed: "
                f"{type(error).__name__}: {error}"
            )
            settled = True
        if settled:
            _done.add(key)
        return settled


def _warm_up(module_name: str, csv_path: str, gfx, cu_num, shape: tuple) -> bool:
    from flydsl.utils import env as fly_env

    from .aot_cache import _cu_num, _target_arch

    if fly_env.compile.compile_only:
        return False
    if not os.path.isfile(csv_path):
        return True
    arch = gfx or _target_arch()
    only = [f"cu_num={_cu_num() if cu_num is None else int(cu_num)}"]
    only += [f"{name}={value}" for name, value in shape]
    stamp = _stamp(module_name, csv_path, [arch, *only])
    if _stamped(stamp):
        return True
    # One lock for every warm-up of this cache directory, so that ranks that
    # meet different shapes first run their replays in turn, not side by
    # side: each replay has its own workers (``_workers``). A process that
    # waits looks for its shape's stamp meanwhile: the shape another process
    # is warming up is settled when that replay ends, not when every replay
    # queued before this one has.
    stamp.parent.mkdir(parents=True, exist_ok=True)
    # No replay outlasts the timeout, so a lock held for longer than every
    # replay queued here could take is not coming back (a process forked from
    # one that held it): go on without the warm-up.
    deadline = time.monotonic() + 4 * _timeout()
    with open(stamp.parent / "warm_up.lock", "a") as lock:
        while not _stamped(stamp):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() > deadline:
                    logger.warning(
                        f"FlyDSL AOT warm-up of {' '.join(only)} skipped: "
                        f"{lock.name} stayed locked"
                    )
                    break
                time.sleep(_LOCK_POLL_SECONDS)
                continue
            try:
                if not _stamped(stamp):  # else it ran since the last look
                    _replay(module_name, csv_path, arch, only, stamp)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            break
    return True


def _stamped(stamp: Path) -> bool:
    """Whether a replay of this shape ran: one that failed is not run again
    (by this process, a process waiting for the lock or a later run) until
    its ``.failed`` file is removed, or the table, the sources or the
    toolchain change. That holds for a failure of the host's too (a timeout
    under load): the file names the replay's log."""
    if stamp.exists():
        return True
    failed = stamp.with_suffix(".failed")
    if not failed.exists():
        return False
    logger.warning(
        f"FlyDSL AOT warm-up skipped, an earlier one failed: "
        f"{failed.read_text().strip()}. Remove {failed} to run it again."
    )
    return True


def _replay(
    module_name: str, csv_path: str, arch: str, only: list, stamp: Path
) -> None:
    from aiter.aot.flydsl.common import replay_env

    from .aot_cache import cache_root

    # The replay process of the arch itself, not the command line that starts
    # one per arch: that one imports aiter and reads the table only to start
    # this one, some seconds a waiting lookup need not pay. It reads the
    # tables this process reads (it inherits ``AITER_CONFIG_*``) with the
    # GPUs hidden, and ends with this process. It imports the aiter this
    # process imported: ``python -m`` would look in the working directory
    # first, and miss an aiter that a ``sys.path`` entry added at run time
    # found; entries built from other sources are filed where no launch of
    # this process looks.
    package_root = str(Path(__file__).resolve().parents[3])
    command = [sys.executable, "-c", _RUNNER, package_root, module_name]
    command += ["--arch", arch, "--csv", csv_path, "--entries-only"]
    command += ["--only", *only]
    env = replay_env(arch, _workers())
    env.update({"AITER_FLYDSL_AOT_CACHE_DIR": str(cache_root()), ENV: "0"})
    log = stamp.with_suffix(".log")
    started = time.time()
    timeout = _timeout()
    logger.info(f"FlyDSL AOT warm-up: {module_name} {' '.join(command[5:])}")
    with open(log, "w") as out:
        try:
            code = subprocess.run(
                command,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            code = f"timed out after {timeout:.0f} s"
    took = time.time() - started
    what = f"{' '.join(only)} of {csv_path} for {arch}"
    if code != 0:
        # The rows that replayed have their entries; launches build the rest.
        reason = f"{what}: exit {code} after {took:.1f} s, see {log}"
        stamp.with_suffix(".failed").write_text(reason + "\n")
        logger.warning(f"FlyDSL AOT warm-up failed: {reason}")
        return
    stamp.write_text(f"{module_name} {' '.join(command[5:])}\n")
    logger.info(f"FlyDSL AOT warm-up of {what}: {took:.1f} s")
