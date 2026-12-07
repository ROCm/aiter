# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the AOT entries of an op the first time a process needs them.

A build prebuilds the MoE and MegaMoE tables only. The replay modules of the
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

No build prebuilds the tuned GEMM tables either (unless it is asked to:
``AITER_FLYDSL_AOT_PREBUILD_GEMM=1``, ``aiter/aot/flydsl/common.py``): a
tuned GEMM lookup warms its own shape up (:func:`warm_up_shape`), also
unless ``AITER_FLYDSL_AOT_WARM_UP=0``. The first lookup of a shape in a process
(N, K and the table's other key columns: a weight dtype, a scale block,
bias, the dtypes of a BF16 GEMM) runs the GEMM replay of the table's rows of
that shape, at every tuned M, for this device::

    python -m aiter.aot.flydsl.gemm --arch <gfx> --csv <table> \\
        --entries-only --cu-num <cu> --only n=<N> k=<K> ...

Only that shape: the runtime reads the merged table of every model, most of
whose shapes a process never meets. Such a replay also visits the M that
rows of other backends serve, which a build's replay has no job for (a
lookup pads M up to an OPUS row whose kernel does not take that M, and the
runtime falls back to a FlyDSL kernel no FlyDSL row names), and it takes few
workers, half of the CPUs and at most 64
(``AITER_FLYDSL_AOT_WARM_UP_JOBS`` names another count): it runs beside a
process that serves, and a shape has some tens of kernels. A process that
waits for another's replay goes on as soon as its own shape is stamped.

A shape's replay is a process of its own, which imports aiter before it
builds anything: some ten seconds a shape, one shape after another, also
where every entry is on disk already. :func:`warm_up_tuned_tables` warms
every shape of the tuned GEMM tables up in one replay per table instead
(``python -m aiter.ops.flydsl.aot_warm_up --tuned-gemm [table ...]`` from a
shell), for a server to call while it starts, with ``AITER_CONFIG_GEMM_*``
naming its model's tables: the lookups of a table warmed up so start no
replay of their own.

A tuned fused-MoE lookup warms its shape up the same way
(``moe_warm_up.warm_up_tuned_shape``; both go through :func:`warm_up_lookup`),
but only with ``AITER_FLYDSL_AOT_WARM_UP=1``: a build prebuilds the MoE
tables. ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0`` turns the lookups' warm-up off,
GEMM and MoE, and leaves the modules' on. Such a replay also makes the calls
of the lookup's caller that no tuned row serves (a token count the shape is
not tuned for, a row of another activation dtype than the runtime derives),
where the runtime's defaults launch FlyDSL kernels no row names
(``aiter.aot.flydsl.moe.default_caller_jobs``).

A MegaMoE instance loads every kernel it may launch, some tens of them, and
a build prebuilds the production profiles only. With
``AITER_FLYDSL_AOT_WARM_UP=1`` the first instance of a profile in a process
runs the MegaMoE replay of that profile (:func:`warm_up_instance`), whose
workers build its kernels side by side.

``--entries-only`` builds what a build's replay builds (and, for a GEMM
shape, what the M that rows of other backends serve fall back to), but tells
the sizes between two jobs apart by the AOT entries they request, which takes
the host code but no trace, and does not trace a kernel that is built again.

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
prebuild to run; for the tuned shapes of a directory it is one warning, not
one per shape, as such a directory may hold a prebuild whose entries the
launches load), a device whose CU count is unknown, and a module with no job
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
# ``0`` turns off the warm-up of a tuned shape at its lookup alone, for an
# image whose build prebuilt the tuned tables: the modules still warm up.
SHAPES_ENV = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"
# Worker processes of a shape's replay, unless ``_JOBS_ENV`` names another
# count: half of the CPUs, and no more than this. A shape has some tens of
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
# The same for a tuned shape: (module, table, cells) -> outcome.
_shapes: dict = {}
# The same for an op instance (``warm_up_instance``): (module, options) -> outcome.
_instances: dict = {}
# The lookups whose warm-up is settled for this process (``warm_up_lookup``):
# (module, table, gfx, cu_num, cells).
_lookups: set = set()
# Tables a lookup's warm-up raised for: each is reported once (and
# ``ImportError``, once a missing part of FlyDSL was reported).
_lookup_errors: set = set()
# Cache directories that cannot be written, whose shapes are not warmed up:
# each is reported once, not at every shape.
_read_only: set = set()
_lock = threading.Lock()


def _unlock_in_child() -> None:
    """A fork while another thread warms up copies the lock held, and the
    thread that would release it is not in the child."""
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_unlock_in_child)


def shapes_enabled() -> bool:
    """Whether a tuned lookup warms its shape up: :func:`enabled`, and not
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0``."""
    return os.environ.get(SHAPES_ENV, "").strip() != "0" and enabled()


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
        os.environ.get(ENV, "").strip() != "0"
        and os.environ.get("AITER_FLYDSL_AOT_RUNTIME_BUILD", "1").strip() != "0"
        and (not aot or os.environ.get("AITER_FLYDSL_AOT_CACHE", "1").strip() != "0")
        and os.environ.get("AITER_AOT_REPLAY") != "1"
    )


# A variable of aiter named in the sources a replay runs: its host code may
# pick other kernels under another value of it (``AITER_FLYDSL_STAGE2_FP8``,
# ``AITER_SITUV2_A8W4``, ``AITER_MOEV2``, ...), and no list of those would
# stay complete.
_AITER_ENV = re.compile(rb"""["'](AITER_[A-Z0-9_]+)["']""")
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
)


@functools.cache
def _sources() -> tuple:
    """A hash of the aiter sources a replay runs, and the variables of aiter
    they name: the ops and their host code (which picks the kernels:
    ``aiter/ops``, and for MoE the modules of the package itself,
    ``fused_moe.py`` and ``fhmoe.py``, and ``aiter/moev2``), the replays, and
    the arch and tuned-table helpers."""
    h = hashlib.sha256()
    names: set = set()
    root = Path(__file__).resolve().parents[2]
    trees = [root / part for part in ("ops", "aot/flydsl", "jit/utils", "moev2")]
    files = sorted({p for tree in trees for p in tree.rglob("*.py") if p.is_file()})
    for path in [*files, *sorted(root.glob("*.py"))]:
        source = path.read_bytes()
        h.update(str(path.relative_to(root)).encode())
        h.update(source)
        names.update(name.decode() for name in _AITER_ENV.findall(source))
    return h.hexdigest(), tuple(sorted(names))


def _stamp_env() -> list:
    """The variables a stamp is made under, with their values: those the AOT
    caches declare (an entry is filed under them, so another value of one
    leaves a warmed module cold) and those of aiter the replayed sources
    name (the host code may pick other kernels under another value)."""
    from aiter.aot.flydsl.sources import AOT_CACHES, COMMON_ENV

    names = {n for n in _sources()[1] if not n.startswith(_NOT_HOST_ENV)}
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
    """Worker processes of a shape's replay. A build's replay takes every CPU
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


def warm_up_shape(module_name: str, csv_path: str, **cells) -> str | None:
    """Unless ``AITER_FLYDSL_AOT_WARM_UP=0``, build the AOT entries of the
    rows of the tuned table ``csv_path`` that have ``cells`` (the shape a lookup
    asks for: ``n``, ``k`` and the table's other key columns), at every tuned
    M, for the current GPU's arch and CU count, as a module's warm-up does:
    those name the directory the entries are filed in. Once per process and
    shape. Without ``cells``, every row of the table for the device, in one
    replay: its shapes then start none (:func:`warm_up_tuned_tables`).
    ``module_name`` is the replay module of the table. Returns as
    :func:`warm_up_module` does."""
    # A table warmed up at once was asked for by name: only a lookup's own
    # warm-up has a switch of its own.
    if not (shapes_enabled() if cells else enabled()):
        return OFF
    shape = tuple(sorted((name, str(value)) for name, value in cells.items()))
    return _settle(
        _shapes,
        (module_name, csv_path, shape),
        f"{dict(shape)} in {csv_path}",
        lambda: _warm_up_shape(module_name, csv_path, shape),
    )


def warm_up_lookup(
    module_name, tuned_file, gfx, cu_num, cells, has_jobs, opt_in=False
) -> bool:
    """:func:`warm_up_shape` as a tuned-table lookup calls it, at every size
    it looks up: a settled lookup returns at once, and nothing here raises
    into one. ``tuned_file`` is the table's path, or a function that names it
    (naming a table of the runtime merges its per-model files, which a lookup
    that warms nothing up must not do on that account). ``gfx`` and
    ``cu_num`` are what the lookup reads rows for: a lookup for another
    device than the current GPU warms nothing up, as the entries of a device
    are filed under its own arch and CU count. ``has_jobs(tuned_file, arch,
    cu_num, cells)`` says whether the replay would select a job: a process
    is not started to build nothing.

    On unless ``AITER_FLYDSL_AOT_WARM_UP=0`` or
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES=0`` (the tuned GEMM tables, which no
    build prebuilds); with ``opt_in``, only with ``AITER_FLYDSL_AOT_WARM_UP=1``
    as well (the MoE tables, which a build prebuilds). Returns whether the
    lookup is settled for this process (a caller that keeps its own record
    need not ask again): not while the warm-up is off, which a tuner may
    turn on again."""
    switch = os.environ.get(ENV, "").strip()
    if (switch != "1") if opt_in else (switch == "0"):
        return False
    if os.environ.get(SHAPES_ENV, "").strip() == "0":
        return False
    return settle_lookup(module_name, tuned_file, gfx, cu_num, cells, has_jobs)


def settle_lookup(module_name, tuned_file, gfx, cu_num, cells, has_jobs) -> bool:
    """:func:`warm_up_lookup` for a caller that has read the two switches
    itself, which a settled lookup then does not read twice (the GEMM
    lookups, which read them before they import this module)."""
    if callable(tuned_file):
        if not shapes_enabled():
            return False
        try:
            tuned_file = tuned_file()
        except Exception:  # noqa: BLE001  the lookup reports its own table
            return False
    cells = {name: str(value) for name, value in cells.items()}
    lookup = (module_name, tuned_file, gfx, cu_num, tuple(sorted(cells.items())))
    if lookup in _lookups:
        return True
    try:
        from aiter.jit.utils.build_targets import base_gfx_arch

        from .aot_cache import _cu_num, _target_arch

        # Off for now (a prebuild, a tuner): nothing to read the table for.
        if not shapes_enabled():
            return False
        arch, cu = _target_arch(), _cu_num()
        if (
            (gfx is not None and base_gfx_arch(gfx) != base_gfx_arch(arch))
            or (cu_num is not None and int(cu_num) != cu)
            or not has_jobs(tuned_file, arch, cu, cells)
        ):
            # Another device's lookup, or no job of the shape here: its
            # launches build what they miss.
            settled = True
        else:
            outcome = warm_up_shape(module_name, tuned_file, **cells)
            # None under COMPILE_ONLY, and off for now (a tuner turns the
            # builds off after aiter is imported): a later lookup asks again.
            settled = outcome is not None and outcome != OFF
    except ImportError as error:
        # A part of FlyDSL is missing (it is optional on some installs): no
        # kernel to warm up, and nothing to tell at every table. Told once
        # where the warm-up was asked for by name.
        asked = os.environ.get(ENV, "").strip() == "1"
        first = ImportError not in _lookup_errors
        _lookup_errors.add(ImportError)
        logger.log(
            logging.WARNING if asked and first else logging.DEBUG,
            f"FlyDSL AOT warm-up of tuned shapes is off: {error}",
        )
        settled = True
    except Exception as error:  # noqa: BLE001  a lookup goes on without it
        if tuned_file not in _lookup_errors:
            _lookup_errors.add(tuned_file)
            logger.warning(
                f"FlyDSL AOT warm-up of the shapes of {tuned_file} skipped: "
                f"{type(error).__name__}: {error}"
            )
        settled = True
    if settled:
        _lookups.add(lookup)
    return settled


def _replay_device(what: str):
    """The device a replay is run for, as (arch, CU count), which name the
    directory its entries are filed in; or what the warm-up of ``what`` comes
    to where none can be run: None under ``COMPILE_ONLY`` (a later call may
    still run it), ``SKIPPED`` without a Python to run it with or a CU count."""
    from flydsl.utils import env as fly_env

    from .aot_cache import _cu_num, _target_arch

    if fly_env.compile.compile_only:
        return None
    if not sys.executable or getattr(sys, "frozen", False):
        return _skipped(what, "no Python to run the replay with", logging.INFO)
    arch, cu = _target_arch(), _cu_num()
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
    """``SKIPPED``, for a warm-up a lookup or an instance asks for in a cache
    directory that cannot be written: one warning per directory, not one per
    shape or profile, as such a directory may hold a prebuild whose entries
    the launches load. ``to_build`` says how else to build them once."""
    first = str(stamp.parent) not in _read_only
    _read_only.add(str(stamp.parent))
    return _skipped(
        what,
        f"{stamp.parent} cannot be written: nothing is warmed up in it at a "
        f"lookup or for an instance. Launches load the entries it holds; "
        f"every process traces the others on the JIT path. To build them "
        f"once, point AITER_FLYDSL_AOT_CACHE_DIR at a writable directory"
        f"{to_build}",
        logging.WARNING if first else logging.DEBUG,
    )


def _run_once(what: str, stamp: Path, replay, covering: Path | None = None) -> str:
    """Run ``replay()``, which stamps ``stamp``, unless another process ran
    it. One lock for every warm-up of a cache directory: a replay takes a
    worker budget of its own, so ranks that start together run their replays
    in turn, not side by side. (A replay that fills FlyDSL's cache has its
    stamps, and so its lock, there: it may run beside one of this directory.)
    A process that waits goes on once another has run this replay, also one
    that failed, or the one ``covering`` stamps (a table's, which builds a
    shape's entries too); not once every replay queued before its own has
    ended."""
    lock = stamp.parent / "warm_up.lock"
    waiting_since = time.time()
    failed = stamp.with_suffix(".failed")

    def ran() -> bool:
        if stamp.exists() or (covering is not None and covering.exists()):
            return True
        try:
            return failed.stat().st_mtime >= waiting_since - 1
        except OSError:
            return False

    with _replay_lock(lock, ran) as locked:
        if covering is not None and covering.exists():
            return ALREADY_WARMED_UP
        stamped = _stamped(stamp, since=waiting_since)
        if stamped:
            return stamped
        if not locked:
            waited = time.time() - waiting_since
            return _skipped(what, f"another process held {lock} for {waited:.0f} s")
        return replay()


def _warm_up_shape(module_name: str, csv_path: str, shape: tuple) -> str | None:
    what = " ".join(f"{name}={value}" for name, value in shape) or csv_path
    device = _replay_device(what)
    if not isinstance(device, tuple):
        return device
    if not os.path.isfile(csv_path):
        return NO_JOB
    arch, cu = device
    only = tuple(f"{name}={value}" for name, value in shape)
    target = [arch, f"cu_num={cu}"]
    # A replay of the whole table for the device built this shape too.
    table = _stamp(module_name, (csv_path,), target, False) if shape else None
    if table is not None and table.exists():
        return ALREADY_WARMED_UP
    stamp = _stamp(module_name, (csv_path,), [*target, *only], False)
    stamped = _stamped(stamp)
    if stamped:
        return stamped
    if not _writable(stamp):
        from aiter.aot.flydsl.common import SHAPE_WARM_UP_MODULES

        # Only the tables no build prebuilds have a prebuild to ask for.
        prebuild = (
            f", or build the image with AITER_FLYDSL_AOT_PREBUILD_GEMM=1 (and "
            f"run it with {SHAPES_ENV}=0)"
            if module_name in SHAPE_WARM_UP_MODULES
            else ""
        )
        return _read_only_skipped(what, stamp, prebuild)

    def replay() -> str:
        # The replay's lookups read the table its jobs come from, also where
        # a lookup was given another file than the runtime's own.
        config_env = getattr(importlib.import_module(module_name), "config_env", None)
        config = config_env([csv_path]) if config_env is not None else None
        outcome = _replay(
            module_name, (csv_path,), arch, cu, stamp, only, _workers(), config
        )
        # The stamp is named after the table as it was read here, and the
        # replay read it after that: the runtime's merged tables are files
        # that another aiter process (another checkout, other
        # ``AITER_CONFIG_*``) writes again. One that changed meanwhile has no
        # stamp, so its shapes are not taken for built.
        if outcome == WARMED_UP:
            after = _stamp(module_name, (csv_path,), [*target, *only], False)
            if after != stamp:
                stamp.unlink(missing_ok=True)
                logger.info(f"FlyDSL AOT warm-up: {csv_path} changed while it ran")
        return outcome

    return _run_once(what, stamp, replay, table)


def warm_up_instance(
    module_name: str, arch: str, tables: tuple = (), **options
) -> str | None:
    """With ``AITER_FLYDSL_AOT_WARM_UP=1``, build the AOT entries of an op
    instance that loads every kernel it may launch (a MegaMoE instance: every
    Stage1/prepare variant at every token bucket, its Stage2, combine and
    small- and large-input kernels) for the current GPU, the first time this
    process makes an instance with these ``options``::

        python -m <module_name> --arch <gfx> --entries-only --cu-num <cu> \
            --<option> <value> ...

    whose worker pool builds the instance's kernels side by side, where its
    launches would build them one after another. ``arch`` is the one arch the
    module replays: another GPU has no job. ``tables`` are the tuned tables
    the instance's host code picks kernels by, which the replay reads as this
    process does: the stamp holds their contents, as a shape's holds its
    table. Once per process and options; returns as :func:`warm_up_module`
    does, and nothing raises."""
    if os.environ.get(ENV, "").strip() != "1" or not enabled():
        return OFF
    profile = tuple(sorted((name, str(value)) for name, value in options.items()))
    return _settle(
        _instances,
        (module_name, profile),
        f"{module_name} {dict(profile)}",
        lambda: _warm_up_instance(module_name, arch, tuple(tables), profile),
    )


def _warm_up_instance(
    module_name: str, arch: str, tables: tuple, profile: tuple
) -> str | None:
    from aiter.jit.utils.build_targets import base_gfx_arch

    what = " ".join([module_name, *(f"{name}={value}" for name, value in profile)])
    device = _replay_device(what)
    if not isinstance(device, tuple):
        return device
    target, cu = device
    if base_gfx_arch(target) != arch:
        return NO_JOB
    args = tuple(
        part
        for name, value in profile
        for part in (f"--{name.replace('_', '-')}", value)
    )
    tables = tuple(path for path in tables if os.path.isfile(path))
    stamp = _stamp(module_name, tables, [arch, f"cu_num={cu}", *args], False)
    stamped = _stamped(stamp)
    if stamped:
        return stamped
    if not _writable(stamp):
        return _read_only_skipped(what, stamp, "")
    return _run_once(
        what,
        stamp,
        lambda: _replay(
            module_name, (), arch, cu, stamp, workers=_workers(), extra=args
        ),
    )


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
    """Warm every tuned shape of the GEMM tables up for the current GPU now,
    one replay per table, rather than a replay per shape at the shape's first
    lookup: for a server to call while it starts. ``csv_paths`` are the
    tables to warm up, by default those the runtime's lookups read (the
    merged table of every model, unless ``AITER_CONFIG_GEMM_*`` names a
    model's own: naming them here merges them). Returns what each table came
    to, by path (:func:`warm_up_module`): a table that was named and does
    not exist is skipped, and one with no FlyDSL row for the device has no
    job. A lookup of a table warmed up so starts no replay; one of an edited
    table, or of another device, still warms its own shape up."""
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
            outcomes[path] = warm_up_shape("aiter.aot.flydsl.gemm", path)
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
    only: tuple = (),
    workers: int | None = None,
    config: dict | None = None,
    extra: tuple = (),
) -> str:
    """Run the replay of ``module_name`` for the device and stamp what it
    came to. ``only`` names the cells of a tuned shape (``--only``), and
    ``workers`` bounds its worker processes (a module's replay takes the
    budget of a build) and ``config`` points the replay's lookups at the
    table (a module's replay reads the runtime's own). ``extra`` are more
    arguments of the replay (an instance's options)."""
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
    if only:
        command += ["--only", *only]
    command += list(extra)
    env = replay_env(arch, workers)
    env.update(config or {})
    env.update({"AITER_FLYDSL_AOT_CACHE_DIR": str(cache_root()), ENV: "0"})
    log = stamp.with_suffix(".log")
    started = time.time()
    timeout = _seconds(_TIMEOUT_ENV, 1800)
    logger.info(f"FlyDSL AOT warm-up: {shlex.join(command)}")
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
    what = " ".join([module_name, *only, *extra, f"for {arch} cu_num={cu}"])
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
