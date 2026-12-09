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
(``aiter.aot.flydsl.call_replay``) at every token count, through
:func:`_run_once` and :func:`_replay` as the modules here are. No build
prebuilds the tuned GEMM or MoE tables or the MegaMoE profiles either,
unless ``AITER_FLYDSL_AOT_PREBUILD_GEMM=1``, ``AITER_FLYDSL_AOT_PREBUILD_MOE=1``
or ``AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1`` asks for it
(``aiter/aot/flydsl/common.py``). ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``
turns the GEMM and MoE calls' warm-up off, and leaves the modules' and
MegaMoE's on. Such a replay takes few workers, half of the CPUs and at most
64 (``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count): it runs beside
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
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger("aiter")

ENV = "AITER_FLYDSL_AOT_WARM_UP"
_TIMEOUT_ENV = "AITER_FLYDSL_AOT_WARM_UP_TIMEOUT"
_RETRY_ENV = "AITER_FLYDSL_AOT_WARM_UP_RETRY"
_JOBS_ENV = "AITER_FLYDSL_AOT_WARM_UP_JOBS"
# ``0`` turns off the warm-up of the GEMM and fused-MoE calls alone
# (``call_warm_up.Entry.switch``), for an image whose build prebuilt the
# tuned tables: the modules still warm up.
SHAPES_ENV = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"
# Worker processes of a call's replay, unless ``_JOBS_ENV`` names another
# count: half of the CPUs, and no more than this. A call has some tens of
# kernels, so more would idle: its replay is a few seconds of starting and
# then as long as its slowest kernel takes to build.
_MAX_WORKERS = 64
_LOCK_POLL_SECONDS = 0.5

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
_lock = threading.Lock()


def _unlock_in_child() -> None:
    """A fork while another thread warms up copies the lock held, and the
    thread that would release it is not in the child."""
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_unlock_in_child)


def switched_off(name: str) -> bool:
    """Whether the switch ``name`` is set off: ``0``, ``false``, ``no`` or
    ``off`` (any case)."""
    return os.environ.get(name, "").strip().lower() in ("0", "false", "no", "off")


def _seconds(name: str, default: float) -> float:
    """A duration variable; one that is not a number is the default."""
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def enabled(aot: bool = True) -> bool:
    """Whether this process warms up. ``aot`` is false for a replay that
    fills FlyDSL's own cache, which AOT mode ``0`` does not turn off."""
    return (
        not switched_off(ENV)
        and not switched_off("AITER_FLYDSL_AOT_RUNTIME_BUILD")
        and (not aot or os.environ.get("AITER_FLYDSL_AOT_CACHE", "1").strip() != "0")
        and os.environ.get("AITER_AOT_REPLAY") != "1"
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
    with _lock:  # a thread that meets a warm-up under way waits for it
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
    for name, bound in ((_JOBS_ENV, False), ("AITER_MAX_JOBS", True)):
        try:
            value = int(os.environ[name])
        except (KeyError, ValueError):
            continue
        if value > 0:
            workers = min(workers, value) if bound else value
    return max(1, workers)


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
    deadline = time.time() + _seconds(_TIMEOUT_ENV, 1800)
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
    change. (This process does not try again: a warm-up is settled once.)
    ``since`` is when a rank began to wait for the lock: a failure after that
    is another rank's try, whatever the delay."""
    if stamp.exists():
        return ALREADY_WARMED_UP
    failed = stamp.with_suffix(".failed")
    try:
        at = failed.stat().st_mtime
        reason = failed.read_text().strip()
    except OSError:
        return None
    retry, tries = _seconds(_RETRY_ENV, 3600), _tries(failed)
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
    extra: tuple = (),
    run=None,
) -> str:
    """Run the replay of ``module_name`` for the device and stamp what it
    came to. ``workers`` bounds its worker processes (a module's replay takes the
    budget of a build) and ``config`` points the replay's lookups at the
    table (a module's replay reads the runtime's own). ``extra`` are more
    arguments of the replay (an instance's options). ``run(command, env,
    log, timeout)`` runs the replay in place of a process of its own (a call
    replay's server) and returns its exit status."""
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
    log = stamp.with_suffix(".log")
    started = time.time()
    timeout = _seconds(_TIMEOUT_ENV, 1800)
    logger.info(f"FlyDSL AOT warm-up: {shlex.join(command)}")
    code = (run or _run_process)(command, env, log, timeout)
    took = time.time() - started
    what = " ".join([module_name, *extra, f"for {arch} cu_num={cu}"])
    failed = stamp.with_suffix(".failed")
    if code != 0:
        # The jobs that replayed have their entries; launches build the rest.
        reason = (
            f"{_tries(failed) + 1} {what}: exit {code} after {took:.1f} s, see {log}"
        )
        failed.write_text(reason + "\n")
        logger.warning(f"FlyDSL AOT warm-up failed: {reason}")
        return FAILED
    stamp.write_text(shlex.join(command) + "\n")
    failed.unlink(missing_ok=True)  # of an earlier try
    logger.info(f"FlyDSL AOT warm-up of {what}: {took:.1f} s")
    return WARMED_UP


def _run_process(command: list, env: dict, log: Path, timeout: float):
    """The exit status of ``command``, its output in ``log``."""
    with open(log, "w") as out:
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
