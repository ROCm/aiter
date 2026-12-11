# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the AOT entries of an op the first time a process needs them.

A build prebuilds nothing unless asked. The replay modules of the
ops without a tuned shape to warm up by (``WARM_UP_MODULES`` in
``aiter/aot/flydsl/sources.py``: the planner, GDN, conv, FP8 attention, QKV
front and unified attention) run at first use instead: the first launch of a
process that finds no entry on disk for a cache one of them fills runs that
module's replay for this GPU's arch
and CU count, in a process of its own::

    python -m aiter.aot.flydsl.<module> --arch <gfx> [--csv <table>] \\
        --entries-only --cu-num <cu>

(through ``aot_warm_up_child.py``, on this process's ``sys.path``) and waits
for it. The replay runs the op's own host code on FakeTensors under
``COMPILE_ONLY`` with the GPUs hidden, in the worker pool a build's replay
uses, so it finds the kernels as the runtime picks them and builds their
entries in this process's AOT cache directory (``FlyDSLAotCache``). This
process never enters ``COMPILE_ONLY`` and launches nothing for it; its
launches then load the entries. The first use therefore pays for the module's
whole job list at once, instead of each kernel's first request paying for its
own: the rows of its tuned table for this device, or, for a module without a
table, its own job list made for this device's CU count, which names the
directory the entries are filed in. A key the replay does not cover is built
at its launch, as before.

``AITER_FLYDSL_AOT_WARM_UP=0`` turns it off. :func:`warm_up_all` warms every
module up at once, for a server to call while it starts instead of stalling
on a first request; ``python -m aiter.ops.flydsl.aot_warm_up`` does the same
from a shell.

A call of a GEMM or fused-MoE entry and a MegaMoE instance are warmed up by
their call signature instead (``call_warm_up.py``): the first launch of a
process that finds no entry inside a call with a signature replays that call
(``aiter.aot.flydsl.call_replay``) at every token count, with the locks
and stamps of its own signature (:func:`stamp_lock`, :func:`replay_slot`,
:func:`run_replay`, :func:`stamp_replay`), not those of a cache directory. No build
prebuilds the tuned GEMM or MoE tables or the MegaMoE profiles either,
unless ``AITER_FLYDSL_AOT_PREBUILD_GEMM=1``, ``AITER_FLYDSL_AOT_PREBUILD_MOE=1``
or ``AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1`` asks for it
(``aiter/aot/flydsl/common.py``). ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``
turns the GEMM and MoE calls' warm-up off, and leaves the modules' and
MegaMoE's on. Such a replay takes few workers, half of the CPUs and at most
32 (``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count): it runs beside
a process that serves.

:func:`warm_up_tuned_tables` builds the kernels of every tuned row of the
GEMM tables in one replay per table (``python -m
aiter.ops.flydsl.aot_warm_up --tuned-gemm [table ...]`` from a shell), for
a server to call while it starts, with ``AITER_CONFIG_GEMM_*`` naming its
model's tables: the replay of a call then finds most of its entries built.

A stamp in the cache directory records a warm-up that ran, under the
toolchain fingerprint and a hash of the table, of the aiter sources a replay
runs and of the variables the AOT caches declare: another process, or a later
run, skips it until one of them changes. Processes take one file lock per
cache directory, so ranks that start together run one replay at a time, each
with the worker budget of a build (``AITER_MAX_JOBS`` bounds it), and a rank
that waited finds the stamp. A rank waits for the lock no longer than a
replay may take.

Nothing here raises: a replay that fails or times out
(``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` seconds, default 1800) logs a warning
naming its log file and leaves a ``.failed`` file beside the stamp. A process
started ``AITER_FLYDSL_AOT_WARM_UP_RETRY`` seconds later (default 3600) runs
it again, three times in all; after that it is not run until the file is
removed or the stamp's inputs change. Launches build what they miss.

Not warmed up: a prebuild, a replay process, a process that may not build at
run time (``AITER_FLYDSL_AOT_RUNTIME_BUILD=0``, the tuners), one that cannot
write the cache directory (it logs a warning, which for a module names the
prebuild to run; for the calls of a directory it is one warning, not one
per call signature, as such a directory may hold a prebuild whose entries
the launches load), a device whose CU count is unknown, and a module with no job
for the device's arch.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import importlib
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

from aiter.aot.flydsl import env as aot_env
from aiter.aot.flydsl.env import env_flag, env_number

logger = logging.getLogger("aiter")

ENV = aot_env.WARM_UP
_TIMEOUT_ENV = aot_env.WARM_UP_TIMEOUT
_RETRY_ENV = aot_env.WARM_UP_RETRY
_JOBS_ENV = aot_env.WARM_UP_JOBS
# ``0`` turns off the warm-up of the GEMM and fused-MoE calls alone
# (``call_warm_up.Entry.switch``), for an image whose build prebuilt the
# tuned tables: the modules still warm up.
SHAPES_ENV = aot_env.WARM_UP_SHAPES
# Worker processes of a call's replay, unless ``_JOBS_ENV`` names another
# count: half of the CPUs, and no more than this. A call has some tens of
# kernels, and its replay is a few seconds of starting and then as long as
# its slowest kernel takes to build: measured on a 256-CPU host, a replay
# takes 6.5 s with 32 or 64 workers and 7.4 s with 16.
_MAX_WORKERS = 32
_LOCK_POLL_SECONDS = 0.2
_DEFAULT_TIMEOUT = 1800.0
_DEFAULT_RETRY = 3600.0

# The script a replay process runs (its doc says why not ``python -m``).
_CHILD = str(Path(__file__).with_name("aot_warm_up_child.py"))
# A replay is run this many times at most, a failed one again after
# ``_RETRY_ENV`` seconds: a failure may be the host's (memory, a timeout under
# load), but one that repeats is a job's, which no further run builds.
_MAX_TRIES = 3

# What a warm-up came to (:func:`warm_up_module`). The first three leave the
# launches of the module's jobs with entries to load.
WARMED_UP = "warmed up"
ALREADY_WARMED_UP = "warmed up earlier"
NO_JOB = "no job for this device"
OFF = "off"
FAILED = "failed"
SKIPPED = "skipped"

# Module name -> what its warm-up came to, once settled for this process.
_outcomes: dict = {}
# The same for a tuned table warmed up at once: (module, table) -> outcome.
_tables: dict = {}
# Cache directories that cannot be written, whose calls are not warmed up:
# each is reported once, not at every call signature.
_read_only: set = set()
# One lock per warm-up (a module, a table, a call signature) of this
# process: a thread that meets a warm-up under way waits for that one, and
# for no other.
_locks: dict = {}
_locks_guard = threading.Lock()


def _unlock_in_child() -> None:
    """A fork while another thread warms up copies its lock held, and the
    thread that would release it is not in the child."""
    global _locks_guard
    _locks_guard = threading.Lock()
    _locks.clear()


os.register_at_fork(after_in_child=_unlock_in_child)


def key_lock(key) -> threading.Lock:
    """The lock of the warm-up ``key`` of this process."""
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


def now() -> float:
    return time.time()


def waited_too_long(since: float) -> bool:
    """Whether a wait that began at ``since`` is as long as a replay may
    take."""
    return time.time() - since >= _timeout()


def pause() -> None:
    time.sleep(_LOCK_POLL_SECONDS)


def _timeout() -> float:
    return env_number(_TIMEOUT_ENV, _DEFAULT_TIMEOUT, minimum=0)


def enabled(aot: bool = True) -> bool:
    """Whether this process warms up. ``aot`` is false for a replay that
    fills FlyDSL's own cache, which AOT mode ``0`` does not turn off."""
    return (
        env_flag(ENV, True)
        and env_flag(aot_env.RUNTIME_BUILD, True)
        and (not aot or os.environ.get("AITER_FLYDSL_AOT_CACHE", "1").strip() != "0")
        and not aot_env.replaying()
    )


# A variable of aiter named in the sources a replay runs: its host code may
# pick other kernels under another value of it (``AITER_FLYDSL_STAGE2_FP8``,
# ``AITER_SITUV2_A8W4``, ``AITER_MOEV2``, ...), and no list of those would
# stay complete.
_AITER_ENV = re.compile(rb"""["'](AITER_[A-Z0-9_]+)["']""")
# And a variable of any other name they read by a literal name
# (``GPTOSS_SWIGLU_MXFP4_BF16_BOUND``: an activation dtype by M).
_READ_ENV = re.compile(
    rb"""(?:environ\.get|environ\.setdefault|getenv)\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']"""
    rb"""|environ\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\]"""
    rb"""|["']([A-Za-z_][A-Za-z0-9_]*)["']\s+(?:not\s+)?in\s+(?:os\.)?environ"""
)
# Those that pick no kernel: the switches of the AOT caches, the replays and
# the warm-up themselves (a stamp is skipped or not under them, and a rank
# may have its own), the tables' paths (a stamp holds their contents),
# logging and monitoring.
_NOT_HOST_ENV = (
    "AITER_FLYDSL_AOT_",
    "AITER_AOT_",
    "AITER_CONFIG_",
    "AITER_SMI_",
    "AITER_LOG_",
    "AITER_MAX_JOBS",
    "AITER_JIT_VERBOSE",
    "AITER_MOE_EXPLAIN",
    # What a replay sets itself, the device (a stamp's target), where caches
    # and toolchains are (the fingerprint), a rank's own devices and heap.
    "COMPILE_ONLY",
    "CU_NUM",
    "GPU_ARCHS",
    "FLYDSL_GPU_ARCH",
    "FLYDSL_RUNTIME_",
    "FLYDSL_AUTOTUNE_CACHE_DIR",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HSA_OVERRIDE_GFX_VERSION",
    "PYTORCH_",
    "TORCH_",
    "ROCM_",
    "HIP_PATH",
    "CC",
    "CXX",
    "HOME",
    "PATH",
    "PYTHONPATH",
    "TMPDIR",
    # Which rank of a job a process is: the ranks of a job share their
    # stamps.
    "LOCAL_RANK",
    "RANK",
    "GROUP_RANK",
    "ROLE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_",
    # What a replay does not inherit (it would record or tune every token
    # count it replays): no part of what a replay ran under.
    *aot_env.TUNING_SWITCHES,
)


@functools.cache
def _sources() -> tuple:
    """A hash of the aiter sources a replay runs, and the variables of aiter
    they name: the ops and their host code (which picks the kernels:
    ``aiter/ops``, and for MoE the modules of the package itself,
    ``fused_moe.py`` and ``fhmoe.py``, and ``aiter/moev2``), the replays, and
    the arch and tuned-table helpers, and the helpers the kernels are
    built from (``aiter/utility``: a declared source of several caches)."""
    h = hashlib.sha256()
    names: set = set()
    root = Path(__file__).resolve().parents[2]
    trees = [
        root / part for part in ("ops", "aot/flydsl", "jit/utils", "moev2", "utility")
    ]
    files = sorted({p for tree in trees for p in tree.rglob("*.py") if p.is_file()})
    for path in [*files, *sorted(root.glob("*.py"))]:
        source = path.read_bytes()
        h.update(str(path.relative_to(root)).encode())
        h.update(source)
        names.update(name.decode() for name in _AITER_ENV.findall(source))
        for found in _READ_ENV.findall(source):
            names.update(name.decode() for name in found if name)
    return h.hexdigest(), tuple(sorted(names))


_NOT_HOST_PREFIXES = tuple(n for n in _NOT_HOST_ENV if n.endswith("_"))
_NOT_HOST_NAMES = frozenset(n for n in _NOT_HOST_ENV if not n.endswith("_"))


def _stamp_env() -> list:
    """The variables a stamp is made under, with their values: those the AOT
    caches declare (an entry is filed under them, so another value of one
    leaves a warmed module cold) and those of aiter the replayed sources
    name (the host code may pick other kernels under another value)."""
    from aiter.aot.flydsl.sources import AOT_CACHES, COMMON_ENV

    names = {
        n
        for n in _sources()[1]
        if not n.startswith(_NOT_HOST_PREFIXES) and n not in _NOT_HOST_NAMES
    }
    names.update(COMMON_ENV)
    for cache in AOT_CACHES.values():
        names.update(cache.get("env", ()))
    return [(n, os.environ.get(n)) for n in sorted(names) if "(" not in n]


# --- What a call replay depended on -----------------------------------------
#
# A stamp of a call replay is named after the call signature and what the
# replay depended on (``<signature>.<dependencies>.done``), and holds those
# dependencies, as the replay itself recorded them:
#
#   sources  the aiter modules its processes imported, each with its hash
#   env      the variables those sources name, with their values
#   tables   the tuned tables it read (``AITER_CONFIG.reads``) and the files
#            the call itself names, each with its hash
#
# A stamp is taken for a warm-up only while all of them still are what they
# were (:func:`deps_changed`). One whose tables changed is stale for good
# and removed; one whose variables or sources are others is another
# environment's (a rank with a variable of its own, a second deployment or
# another aiter on the same directory) and stays beside this one's, up to
# ``_MAX_DEP_STAMPS`` of them. A table is recorded with the value of the
# variable that names it (``AITER_CONFIG_*``, no variable of ``env``): a
# process that points it at another table is another environment, which
# leaves the stamp to the one that read it. Nothing is listed by hand: an edit to a file
# the replay never imported leaves the stamp, and a table an op starts to
# read is in the next stamp. Not seen: a variable read through a name that
# is no literal in the sources (``COMMON_ENV`` and the AOT caches' declared
# variables are always held), and a file read other than as a tuned table.


def _aiter_root() -> Path:
    return Path(__file__).resolve().parents[2]


@functools.cache
def _source_digest(path: str) -> str | None:
    """Of an aiter source as this process first found it."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _file_digest(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def imported_sources() -> list:
    """The aiter sources this process imported, relative to the package."""
    root = str(_aiter_root()) + os.sep
    files = set()
    for name, module in list(sys.modules.items()):
        if not name.startswith("aiter"):
            continue
        path = getattr(module, "__file__", None)
        if path and path.endswith(".py"):
            path = os.path.abspath(path)
            if path.startswith(root):
                files.add(path[len(root) :])
    return sorted(files)


def _host_env(name: str) -> bool:
    return not name.startswith(_NOT_HOST_PREFIXES) and name not in _NOT_HOST_NAMES


def replay_deps(sources, reads: dict, named=()) -> dict:
    """What a replay depended on (see above), for its stamp: ``sources``
    the files its processes imported, ``reads`` the tuned tables they read
    (``AITER_CONFIG.reads``), ``named`` the files the call names."""
    from aiter.aot.flydsl.sources import AOT_CACHES, COMMON_ENV

    root = _aiter_root()
    names = set(COMMON_ENV)
    for cache in AOT_CACHES.values():
        names.update(cache.get("env", ()))
    hashes = {}
    for rel in sorted(set(sources)):
        try:
            source = (root / rel).read_bytes()
        except OSError:
            continue
        hashes[rel] = hashlib.sha256(source).hexdigest()
        names.update(name.decode() for name in _AITER_ENV.findall(source))
        for found in _READ_ENV.findall(source):
            names.update(name.decode() for name in found if name)
    env = {n: os.environ.get(n) for n in sorted(names) if "(" not in n and _host_env(n)}
    tables = [_table_dep(config, path) for config, path in sorted(reads.items())]
    tables += [
        {"path": os.path.abspath(path), "sha": _file_digest(path)}
        for path in sorted(set(named))
    ]
    return {"sources": hashes, "env": env, "tables": tables}


def _table_dep(config, path: str) -> dict:
    """A tuned table a replay read (``AITER_CONFIGS.get_config_file(*config)``
    answered ``path``), for its stamp: the table's hash, and the value of
    the variable that names it (``config[0]``)."""
    return {
        "config": list(config),
        "sha": _file_digest(path),
        "set_to": os.environ.get(config[0]),
    }


@functools.cache
def _config_file(config: tuple, set_to: str | None) -> str:
    """The tuned table ``AITER_CONFIGS.get_config_file(*config)`` names,
    asked once per process and value of its variable (naming it merges its
    per-model files)."""
    from aiter.jit.core import AITER_CONFIGS

    return AITER_CONFIGS.get_config_file(*config)


def deps_changed(deps: dict) -> tuple | None:
    """What of ``deps`` (a stamp's) is no longer what the replay found:
    (``"sources"``, ``"tables"`` or ``"env"``, what changed), or None."""
    root = _aiter_root()
    for rel, digest in deps.get("sources", {}).items():
        if _source_digest(str(root / rel)) != digest:
            return "sources", f"aiter/{rel} changed"
    for table in deps.get("tables", ()):
        if "config" in table:
            config = tuple(table["config"])
            set_to = os.environ.get(config[0])
            if "set_to" in table and set_to != table["set_to"]:
                # Another table named: another environment's stamp.
                return "env", f"{config[0]} is {set_to!r}, was {table['set_to']!r}"
            path = _config_file(config, set_to)
        else:
            path = table["path"]
        if _file_digest(path) != table["sha"]:
            return "tables", f"the table {path} changed"
    for name, value in deps.get("env", {}).items():
        if os.environ.get(name) != value:
            return "env", f"{name} is {os.environ.get(name)!r}, was {value!r}"
    return None


def _deps_digest(deps: dict) -> str:
    text = json.dumps(deps, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def dep_stamps(stamp: Path) -> list:
    """The stamps of the call replay ``stamp`` names: one for each set of
    dependencies it ran under."""
    return sorted(stamp.parent.glob(f"{stamp.stem}.*.done"))


def valid_stamp(stamp: Path) -> Path | None:
    """The stamp of the call replay ``stamp`` names whose dependencies still
    hold in this process; one whose tables changed is removed."""
    for each in dep_stamps(stamp):
        deps = read_deps(each)
        try:
            changed = (
                deps_changed(deps) if deps is not None else ("unreadable", "no record")
            )
        except (AttributeError, TypeError):  # a torn file
            changed = ("unreadable", "no record")
        if changed is None:
            # (Used: the last to be dropped where there are too many.)
            with contextlib.suppress(OSError):
                os.utime(each)
            return each
        if changed[0] in ("tables", "unreadable"):
            # A table is the cache directory's users' alike: stale for all.
            logger.info(f"FlyDSL AOT warm-up: {each.name} is stale ({changed[1]})")
            with contextlib.suppress(OSError):
                each.unlink()
        else:
            # Other variables, or other sources (another aiter on the same
            # cache directory, during an upgrade): theirs, left to them.
            logger.debug(
                f"FlyDSL AOT warm-up: {each.name} is another environment's "
                f"({changed[1]})"
            )
    return None


# The stamps of one call replay that are kept: those of the environments
# and aiter versions that share a cache directory, the oldest dropped.
_MAX_DEP_STAMPS = 8


def read_deps(stamp: Path) -> dict | None:
    """The dependencies a stamp holds (None: it holds none, or is not
    there)."""
    try:
        text = stamp.read_text()
    except OSError:
        return None
    if not text.startswith("{"):
        return None
    try:
        deps = json.loads(text).get("deps")
    except (ValueError, AttributeError):
        return None
    return deps if isinstance(deps, dict) else None


def _stamp(name: str, csv_paths: tuple, target: list[str], jit: bool) -> Path:
    """The stamp of a replay, in the cache it fills: the AOT cache directory,
    or FlyDSL's own (``jit``), so that clearing a cache clears its stamps."""
    from flydsl.utils import env as fly_env

    from .aot_cache import cache_root, fingerprint

    ident = (name, target, _sources()[0], _stamp_env())
    h = hashlib.sha256(repr(ident).encode())
    for csv_path in csv_paths:
        with open(csv_path, "rb") as f:
            h.update(f.read())
    root = Path(fly_env.runtime.cache_dir) / "aiter_warm_up" if jit else cache_root()
    return root / fingerprint() / "warm_up" / f"{h.hexdigest()[:24]}.done"


def warm_up_module(name: str) -> str | None:
    """Build what the replay module ``aiter.aot.flydsl.<name>`` of
    ``sources.WARM_UP_MODULES`` builds for the current GPU, once per process,
    unless ``AITER_FLYDSL_AOT_WARM_UP=0``. Returns what it came to (one of
    this module's outcomes, e.g. ``WARMED_UP``), which also says that the
    module is settled for this process; None under ``COMPILE_ONLY``, where a
    later call may still warm it up. Nothing raises."""
    from aiter.aot.flydsl.sources import WARM_UP_MODULES

    jit = bool(WARM_UP_MODULES[name].get("jit"))
    # Asked at each call: a tuner turns the builds off after aiter is imported.
    if not enabled(aot=not jit):
        return OFF
    return _settle(_outcomes, name, name, lambda: _warm_up(name))


def _settle(settled: dict, key, what: str, warm_up) -> str | None:
    """What ``warm_up()`` comes to, run once per process and ``key`` of
    ``settled``: an outcome is kept, and None (``COMPILE_ONLY``) is asked
    again. An exception is a failure that is logged: nothing raises."""
    outcome = settled.get(key)
    if outcome is not None:
        return outcome
    # A thread that meets this warm-up under way waits for it.
    with key_lock((id(settled), key)):
        outcome = settled.get(key)
        if outcome is None:
            try:
                outcome = warm_up()
            except Exception as error:  # noqa: BLE001  launches build what they miss
                logger.warning(
                    f"FlyDSL AOT warm-up of {what} failed: "
                    f"{type(error).__name__}: {error}"
                )
                outcome = FAILED
            if outcome is not None:
                settled[key] = outcome
        return outcome


def _seconds(name: str, default: float) -> float:
    """A duration variable; one that is not a number is the default."""
    return env_number(name, default)


def _workers() -> int:
    """Worker processes of a call's replay. A build's replay takes every CPU
    it may; this one runs beside the process that waits for it, the other
    ranks loading their weights and whatever else the host serves, so it
    takes half of the CPUs this process may use, at most ``_MAX_WORKERS``.
    ``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count;
    ``AITER_MAX_JOBS``, where it is lower, still bounds it."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on this platform
        cpus = os.cpu_count() or 1
    workers = min(_MAX_WORKERS, cpus // 2)
    jobs = aot_env.env_int(_JOBS_ENV, 0)
    if jobs > 0:
        workers = jobs
    bound = aot_env.env_int("AITER_MAX_JOBS", 0)
    if bound > 0:
        workers = min(workers, bound)
    return max(1, workers)


def _replay_slots() -> int:
    """How many call replays of a cache directory run at once: as many as
    fit, with their workers (:func:`_workers`), in half of the CPUs this
    process may use. Ranks that start together, or threads with different
    signatures, replay side by side up to that; the next one waits for a
    slot."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on this platform
        cpus = os.cpu_count() or 1
    return max(1, (cpus // 2) // _workers())


@contextlib.contextmanager
def replay_slot(directory: Path):
    """Hold one of the directory's slots for a call replay
    (:func:`_replay_slots`: its file locks ``slot<i>.lock``), waiting for
    one no longer than a replay may take; then the replay runs without
    one, rather than not at all."""
    count, deadline = _replay_slots(), time.time() + _timeout()
    with contextlib.ExitStack() as held:
        files = [
            held.enter_context(open(directory / f"slot{i}.lock", "a"))
            for i in range(count)
        ]
        while True:
            for f in files:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
                return
            if time.time() >= deadline:
                logger.warning(
                    f"FlyDSL AOT warm-up: no replay slot of {directory} came "
                    f"free; replaying beside {count} others"
                )
                yield
                return
            time.sleep(_LOCK_POLL_SECONDS)


@contextlib.contextmanager
def stamp_lock(stamp: Path, wait: bool = True, since: float | None = None):
    """Hold the lock of one replay (``<stamp>.lock``): of the processes
    that want the same replay one runs it and the others wait for it;
    replays of other stamps are not waited for. Yields whether the lock is
    held: False at once if another process holds it and ``wait`` is false;
    else after the time a replay may take, or once the other process
    stamped the replay or failed at it (after ``since``)."""
    failed = stamp.with_suffix(".failed")

    def ran() -> bool:
        if stamp.exists():
            return True
        if since is None:
            return False
        # A stamp or a failure written since this process began to wait.
        for path in (*dep_stamps(stamp), failed):
            with contextlib.suppress(OSError):
                if path.stat().st_mtime >= since - 1:
                    return True
        return False

    deadline = time.time() + _timeout()
    with open(stamp.with_suffix(".lock"), "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not wait or time.time() >= deadline or ran():
                    yield False
                    return
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def warm_up_table(module_name: str, csv_path: str) -> str | None:
    """Unless ``AITER_FLYDSL_AOT_WARM_UP=0``, build the AOT entries of every
    row of the tuned table ``csv_path`` for the current GPU's arch and CU
    count, in one replay of the table's module ``module_name``, once per
    process (:func:`warm_up_tuned_tables`). Returns as
    :func:`warm_up_module` does."""
    if not enabled():
        return OFF
    return _settle(
        _tables,
        (module_name, csv_path),
        csv_path,
        lambda: _warm_up_table(module_name, csv_path),
    )


def _device():
    """The current GPU as (arch, CU count), or None in a process with none
    to detect (no device visible to torch, none FlyDSL finds and no
    ``FLYDSL_GPU_ARCH``: a CPU test, an offline tool), which has nothing to
    warm up and nothing to be told."""
    from .aot_cache import _cu_num, _target_arch

    try:
        return _target_arch(), _cu_num()
    except RuntimeError as error:
        logger.debug(f"FlyDSL AOT warm-up: no device to warm up for: {error}")
        return None


def _replay_device(what: str):
    """The device a replay is run for, as (arch, CU count), which name the
    directory its entries are filed in; or what the warm-up of ``what`` comes
    to where none can be run: None under ``COMPILE_ONLY`` (a later call may
    still run it), ``SKIPPED`` without a Python to run it with, a device or
    a CU count."""
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        return None
    if not sys.executable or getattr(sys, "frozen", False):
        return _skipped(what, "no Python to run the replay with", logging.INFO)
    device = _device()
    if device is None:
        return SKIPPED
    arch, cu = device
    if cu <= 0:
        # aot_cache._cu_num: no job would be made for this device.
        return _skipped(what, "the device's CU count is unknown", logging.INFO)
    return arch, cu


def _writable(stamp: Path) -> bool:
    """Whether the directory of ``stamp`` is there, or can be made, and can
    be written: a replay's stamp, log and lock are files of it."""
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        return os.access(stamp.parent, os.W_OK)
    except OSError:
        return False


def _read_only_skipped(what: str, stamp: Path, to_build: str) -> str:
    """``SKIPPED``, for a warm-up a call asks for in a cache directory that
    cannot be written: one warning per directory, not one per call
    signature, as such a directory may hold a prebuild whose entries the
    launches load. ``to_build`` says how else to build them once."""
    first = str(stamp.parent) not in _read_only
    _read_only.add(str(stamp.parent))
    return _skipped(
        what,
        f"{stamp.parent} cannot be written: no call is warmed up in it. "
        f"Launches load the entries it holds; "
        f"every process traces the others on the JIT path. To build them "
        f"once, point AITER_FLYDSL_AOT_CACHE_DIR at a writable directory"
        f"{to_build}",
        logging.WARNING if first else logging.DEBUG,
    )


def _run_once(what: str, stamp: Path, replay) -> str:
    """Run ``replay()``, which stamps ``stamp``, unless another process ran
    it. One lock for every warm-up of a cache directory: a replay takes a
    worker budget of its own, so ranks that start together run their replays
    in turn, not side by side. (A replay that fills FlyDSL's cache has its
    stamps, and so its lock, there: it may run beside one of this directory.)
    A process that waits goes on once another has run this replay, also one
    that failed; not once every replay queued before its own has ended."""
    lock = stamp.parent / "warm_up.lock"
    waiting_since = time.time()
    failed = stamp.with_suffix(".failed")

    def ran() -> bool:
        if stamp.exists():
            return True
        try:
            return failed.stat().st_mtime >= waiting_since - 1
        except OSError:
            return False

    with _replay_lock(lock, ran) as locked:
        stamped = _stamped(stamp, since=waiting_since)
        if stamped:
            return stamped
        if not locked:
            waited = time.time() - waiting_since
            return _skipped(what, f"another process held {lock} for {waited:.0f} s")
        return replay()


def _warm_up_table(module_name: str, csv_path: str) -> str | None:
    device = _replay_device(csv_path)
    if not isinstance(device, tuple):
        return device
    if not os.path.isfile(csv_path):
        return NO_JOB
    arch, cu = device
    target = [arch, f"cu_num={cu}"]
    stamp = _stamp(module_name, (csv_path,), target, False)
    stamped = _stamped(stamp)
    if stamped:
        return stamped
    if not _writable(stamp):
        from aiter.aot.flydsl.common import PREBUILD_ENVS

        prebuild = (
            f", or build the image with {PREBUILD_ENVS[module_name]}=1"
            if module_name in PREBUILD_ENVS
            else ""
        )
        return _read_only_skipped(csv_path, stamp, prebuild)

    def replay() -> str:
        # The replay's lookups read the table its jobs come from, also where
        # it is another file than the runtime's own.
        config_env = getattr(importlib.import_module(module_name), "config_env", None)
        config = config_env([csv_path]) if config_env is not None else None
        outcome = _replay(module_name, (csv_path,), arch, cu, stamp, _workers(), config)
        # The stamp is named after the table as it was read here, and the
        # replay read it after that: the runtime's merged tables are files
        # that another aiter process (another checkout, other
        # ``AITER_CONFIG_*``) writes again. One that changed meanwhile has no
        # stamp, so its rows are not taken for built.
        if outcome == WARMED_UP:
            if _stamp(module_name, (csv_path,), target, False) != stamp:
                stamp.unlink(missing_ok=True)
                logger.info(f"FlyDSL AOT warm-up: {csv_path} changed while it ran")
        return outcome

    return _run_once(csv_path, stamp, replay)


def warm_up_all(names=None) -> dict:
    """Warm up every op no build prebuilds (``sources.WARM_UP_MODULES``, or
    those of ``names``) for the current GPU now, rather than at each op's
    first launch: for a server to call while it starts, before it takes
    requests. Returns what each module came to, by name
    (:func:`warm_up_module`). ``python -m aiter.ops.flydsl.aot_warm_up
    [name ...]`` does the same from a shell, e.g. to fill a cache directory
    when an image is first run on its device, and fails unless every module
    has its entries."""
    from aiter.aot.flydsl.sources import WARM_UP_MODULES

    return {name: warm_up_module(name) for name in names or WARM_UP_MODULES}


def warm_up_tuned_tables(csv_paths=None) -> dict:
    """Build the kernels of every tuned row of the GEMM tables for the
    current GPU now, one replay per table (``aiter.aot.flydsl.gemm``, as a
    build with ``AITER_FLYDSL_AOT_PREBUILD_GEMM=1`` runs it): for a server
    to call while it starts, so that the replay of a GEMM call at its first
    call (``call_warm_up.py``) finds most entries built. ``csv_paths`` are
    the tables, by default those the runtime's lookups read (the merged
    table of every model, unless ``AITER_CONFIG_GEMM_*`` names a model's
    own: naming them here merges them). Returns what each table came to, by
    path (:func:`warm_up_module`): a table that was named and does not exist
    is skipped, and one with no FlyDSL row for the device has no job."""
    from aiter.aot.flydsl import gemm
    from aiter.ops.gemm_op_common import has_device_rows

    from .aot_cache import _cu_num, _target_arch

    paths = list(gemm.DEFAULT_CSVS) if csv_paths is None else list(csv_paths)
    outcomes = {}
    for path in paths:
        if not os.path.isfile(path):
            # A table that was named must exist; a default one may not.
            named = csv_paths is not None
            outcomes[path] = _skipped(path, "no such table") if named else NO_JOB
        elif enabled() and not has_device_rows(path, _target_arch(), _cu_num()):
            outcomes[path] = NO_JOB  # no process to build nothing
        else:
            outcomes[path] = warm_up_table("aiter.aot.flydsl.gemm", path)
    return outcomes


def _warm_up(name: str) -> str | None:
    from flydsl.utils import env as fly_env

    from aiter.aot.flydsl.sources import WARM_UP_MODULES
    from aiter.jit.utils.build_targets import base_gfx_arch

    spec = WARM_UP_MODULES[name]
    jit = bool(spec.get("jit"))
    if jit and not fly_env.runtime.enable_cache and not fly_env.compile.compile_only:
        return OFF  # nothing would keep what the replay compiles
    device = _replay_device(name)
    if not isinstance(device, tuple):
        return device
    arch, cu = device
    if "archs" in spec and base_gfx_arch(arch) not in spec["archs"]:
        return NO_JOB  # its job list is for other archs: no replay to start
    csv_paths = ()
    if "table" in spec:
        from aiter.jit.core import AITER_CONFIGS

        # The table the runtime reads, as the replay's own default is.
        table = getattr(AITER_CONFIGS, spec["table"])
        if not os.path.isfile(table):
            return NO_JOB
        csv_paths = (table,)
    stamp = _stamp(name, csv_paths, [arch, f"cu_num={cu}"], jit)
    stamped = _stamped(stamp)
    if stamped:
        return stamped
    module_name = f"aiter.aot.flydsl.{name}"
    if not _writable(stamp):
        # Launches cannot build either: every process traces on the JIT path.
        tables = ["--csv", *csv_paths] if csv_paths else []
        prebuild = [f"GPU_ARCHS={arch}", "python -m", module_name, *tables]
        prebuild += ["--cu-num", str(cu)]
        return _skipped(
            name,
            f"{stamp.parent} cannot be written. Prebuild where the cache can "
            f"be written ({' '.join(prebuild)}), or point it at a writable "
            f"directory",
        )
    return _run_once(
        name, stamp, lambda: _replay(module_name, csv_paths, arch, cu, stamp)
    )


def _skipped(name: str, why: str, level: int = logging.WARNING) -> str:
    logger.log(level, f"FlyDSL AOT warm-up of {name} skipped: {why}")
    return SKIPPED


@contextlib.contextmanager
def _replay_lock(path: Path, ran=None):
    """Hold the lock of a cache directory's warm-ups; yields False instead,
    after the time a replay may take (``_TIMEOUT_ENV``), if other processes
    hold it that long: a rank must not wait without end for replays that
    hang, or for one whose process was stopped. Also once ``ran()`` says
    that another process ran the replay this one waits to run."""
    deadline = time.time() + _timeout()
    with open(path, "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= deadline or (ran is not None and ran()):
                    yield False
                    return
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _tries(failed: Path) -> int:
    """How many times the replay of a ``.failed`` file ran: its first word."""
    try:
        return int(failed.read_text().split(None, 1)[0])
    except (OSError, ValueError, IndexError):
        return 0


def _stamped(stamp: Path, since: float | None = None) -> str | None:
    """What an earlier run of this replay came to: ``ALREADY_WARMED_UP``,
    ``FAILED``, or None if it is to run now. One that failed is run again by
    a process started ``AITER_FLYDSL_AOT_WARM_UP_RETRY`` seconds later
    (default 3600), ``_MAX_TRIES`` times in all: after that only when its
    ``.failed`` file is removed, or the table, the sources or the toolchain
    change (a call replay's: or it ran under another environment's
    variables). (This process does not try again: a warm-up is settled once.)
    ``since`` is when a rank began to wait for the lock: a failure after that
    is another rank's try, whatever the delay."""
    if stamp.exists() or valid_stamp(stamp) is not None:
        return ALREADY_WARMED_UP
    failed = stamp.with_suffix(".failed")
    try:
        at = failed.stat().st_mtime
        reason, _, recorded = failed.read_text().strip().partition("\n")
    except OSError:
        return None
    if recorded:
        # A call replay's failure, with what it depended on: one of a source
        # or a table that changed since, or of another environment's
        # variables (another value of a variable its sources name, another
        # table named), is no failure of what is there now.
        try:
            changed = deps_changed(json.loads(recorded))
        except (ValueError, AttributeError, TypeError):  # no record of ours
            changed = None
        # Not a failure of what is there now: run it. (The file stays: it is
        # another aiter's or environment's while two share the directory,
        # and the next failure, or stamp, of this one replaces it.) Another
        # environment's failure, though, is run again only while the tries
        # of the file (both environments') last: two deployments that both
        # fail would otherwise replay at every process start, each taking
        # the other's failure for a stale one.
        if changed is not None and (changed[0] != "env" or _tries(failed) < _MAX_TRIES):
            logger.info(f"FlyDSL AOT warm-up: {failed.name} is stale ({changed[1]})")
            return None
    retry, tries = env_number(_RETRY_ENV, _DEFAULT_RETRY, minimum=0), _tries(failed)
    another_rank_s = since is not None and at >= since - 1  # mtime granularity
    if tries < _MAX_TRIES and time.time() - at >= retry and not another_rank_s:
        return None
    when = (
        f"a process started {retry:.0f} s after the failure tries again"
        if tries < _MAX_TRIES
        else f"it failed {tries} times and is not tried again"
    )
    logger.warning(
        f"FlyDSL AOT warm-up skipped, an earlier one failed: {reason}. "
        f"Remove {failed} to run it again; {when}."
    )
    return FAILED


def _replay(
    module_name: str,
    csv_paths: tuple,
    arch: str,
    cu: int,
    stamp: Path,
    workers: int | None = None,
    config: dict | None = None,
) -> str:
    """Run the replay of ``module_name`` for the device and stamp what it
    came to. ``workers`` bounds its worker processes (a module's replay takes the
    budget of a build) and ``config`` points the replay's lookups at the
    table (a module's replay reads the runtime's own)."""
    code, took, command, log = run_replay(
        module_name, arch, cu, stamp.with_suffix(".log"), csv_paths, workers, config
    )
    return stamp_replay(
        stamp, f"{module_name} for {arch} cu_num={cu}", code, took, command, log
    )


def run_replay(
    module_name: str,
    arch: str,
    cu: int,
    log: Path,
    csv_paths: tuple = (),
    workers: int | None = None,
    config: dict | None = None,
    extra: tuple = (),
) -> tuple:
    """Run the replay of ``module_name`` for the device, its output in
    ``log``: (its exit status, or what else ended it; the seconds it took;
    its command; ``log``). ``extra`` are more arguments of the replay (a
    call replay's signature files)."""
    from aiter.aot.flydsl.common import replay_env

    from .aot_cache import cache_root

    # The replay process of the arch itself, not the command line that starts
    # one per arch: that one imports aiter and reads the table only to start
    # this one, some seconds a waiting launch need not pay. It reads the
    # tables this process reads (it inherits ``AITER_CONFIG_*``) with the
    # GPUs hidden, and ends with this process. An entry of ``sys.path`` that
    # is no string names nothing to import from.
    paths = os.pathsep.join(p for p in sys.path if isinstance(p, str))
    command = [sys.executable, _CHILD, paths, str(os.getpid()), module_name]
    command += ["--arch", arch]
    if csv_paths:
        command += ["--csv", *csv_paths]
    command += ["--entries-only", "--cu-num", str(cu)]
    command += list(extra)
    env = replay_env(arch, workers)
    env.update(config or {})
    env.update({"AITER_FLYDSL_AOT_CACHE_DIR": str(cache_root()), ENV: "0"})
    started = time.time()
    logger.info(f"FlyDSL AOT warm-up: {shlex.join(command)}")
    code = _run_process(command, env, log, _timeout())
    return code, time.time() - started, command, log


def _prune(stamp: Path) -> None:
    """Drop the least recently used stamps of a call replay past
    ``_MAX_DEP_STAMPS`` (another process may drop one meanwhile)."""

    def used(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    for old in sorted(dep_stamps(stamp), key=used)[:-_MAX_DEP_STAMPS]:
        with contextlib.suppress(OSError):
            old.unlink()


def stamp_replay(
    stamp: Path,
    what: str,
    code,
    took: float,
    command: list,
    log: Path,
    deps: dict | None = None,
) -> str:
    """Stamp what a replay came to (``code``: its exit status, or what else
    ended it): the stamp, with what the replay depended on (``deps``, a call
    replay's), or a ``.failed`` file."""
    failed = stamp.with_suffix(".failed")
    if code != 0:
        # The jobs that replayed have their entries; launches build the rest.
        reason = (
            f"{_tries(failed) + 1} {what}: exit {code} after {took:.1f} s, see {log}"
        )
        # (With what a call replay depended on: ``_stamped`` runs it again
        # once a source or a table of those changed.)
        failed.write_text(reason + "\n" + (json.dumps(deps) + "\n" if deps else ""))
        logger.warning(f"FlyDSL AOT warm-up failed: {reason}")
        return FAILED
    if deps is None:
        text = shlex.join(command) + "\n"
    else:
        text = json.dumps({"command": shlex.join(command), "deps": deps}) + "\n"
        stamp = stamp.with_suffix(f".{_deps_digest(deps)}.done")
    tmp = stamp.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text)
    os.replace(tmp, stamp)
    if deps is not None:
        _prune(stamp.with_suffix("").with_suffix(".done"))
    failed.unlink(missing_ok=True)  # of an earlier try
    logger.info(f"FlyDSL AOT warm-up of {what}: {took:.1f} s")
    return WARMED_UP


def _run_process(command: list, env: dict, log: Path, timeout: float):
    """The exit status of ``command``, its output in ``log``."""
    with open(log, "w") as out:
        out.write(f"$ {shlex.join(command)}\n")
        out.flush()
        try:
            return subprocess.run(
                command,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            return f"timed out after {timeout:.0f} s"


def main() -> None:
    import argparse

    from aiter.aot.flydsl.sources import WARM_UP_MODULES

    parser = argparse.ArgumentParser(
        description="Warm up the FlyDSL ops no build prebuilds, for this GPU."
    )
    parser.add_argument(
        "modules",
        nargs="*",
        choices=[*WARM_UP_MODULES, []],
        metavar="module",
        help=f"default: all of {', '.join(WARM_UP_MODULES)}",
    )
    parser.add_argument(
        "--tuned-gemm",
        nargs="*",
        metavar="CSV",
        help="warm every shape of the tuned GEMM tables up (these files; by "
        "default the tables the runtime reads), one replay per table; "
        "without a module name, only those",
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parser.parse_args()
    outcomes = {}
    if args.modules or args.tuned_gemm is None:
        outcomes.update(warm_up_all(args.modules))
    if args.tuned_gemm is not None:
        outcomes.update(warm_up_tuned_tables(args.tuned_gemm or None))
    for name, outcome in outcomes.items():
        print(f"{name}: {outcome or 'not settled (COMPILE_ONLY)'}")
    ready = {WARMED_UP, ALREADY_WARMED_UP, NO_JOB}
    sys.exit(0 if all(outcome in ready for outcome in outcomes.values()) else 1)


if __name__ == "__main__":
    main()
