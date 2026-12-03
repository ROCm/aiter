# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the AOT entries of a tuned table the first time a process reads it.

``AITER_FLYDSL_AOT_WARM_UP=1`` turns it on. An op's tuned-config lookup then
calls :func:`warm_up` with its replay module (``aiter.aot.flydsl.gemm``) and
the table it reads. The first call for a table runs that module's replay of
the table's rows of this GPU's arch and CU count, in a process of its own::

    python -m aiter.aot.flydsl.gemm --csv <table> --rows-only --only cu_num=<cu>

and waits for it. The replay runs the op's own host code on FakeTensors under
``COMPILE_ONLY`` with the GPUs hidden, in the worker pool a build's replay
uses, so it finds the kernels of every tuned shape and M as the runtime picks
them, and builds their entries in this process's AOT cache directory
(``FlyDSLAotCache``). This process never enters ``COMPILE_ONLY`` and launches
nothing for it; its launches then load the entries. The table's first lookup
therefore pays for all of it at once, instead of each shape and M's first
request paying for its own.

The table is the one the runtime reads: the merged table of every model by
default, or the files ``AITER_CONFIG_*`` names. Point that variable at a
model's own table to warm up that model only.

``--rows-only`` replays each row at its tuned M only. A kernel the runtime
switches to at an M between two rows, or below the smallest one, is not
built here: the launch that misses it builds it, as before.

A stamp in the cache directory records a table that was warmed up, under the
toolchain fingerprint and a hash of the table and of aiter's FlyDSL sources:
another process, or a later run, skips it until one of them changes. Ranks
that start together take a file lock, so one builds and the others wait.

Nothing here raises: a replay that fails or times out
(``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` seconds, default 1800) logs a warning
naming its log file, and launches build what they miss. A prebuild, a replay
process and a process that may not build at run time
(``AITER_FLYDSL_AOT_RUNTIME_BUILD=0``, the tuners) do not warm up.
"""

from __future__ import annotations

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

_done: set = set()
_lock = threading.Lock()


def enabled() -> bool:
    return (
        os.environ.get(ENV) == "1"
        and os.environ.get("AITER_FLYDSL_AOT_RUNTIME_BUILD") != "0"
        and os.environ.get("AITER_AOT_REPLAY") != "1"
    )


@functools.cache
def _sources_digest() -> str:
    """Hash of every FlyDSL source of aiter: the ops and their replays."""
    from .aot_cache import _hash_tree

    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[2]
    for part in ("ops/flydsl", "aot/flydsl"):
        _hash_tree(h, root / part, ("*.py",), contents=True)
    return h.hexdigest()


def _stamp(module_name: str, csv_path: str, only: list[str]) -> Path:
    from .aot_cache import cache_root, fingerprint

    h = hashlib.sha256(repr((module_name, only, _sources_digest())).encode())
    with open(csv_path, "rb") as f:
        h.update(f.read())
    return cache_root() / fingerprint() / "warm_up" / f"{h.hexdigest()[:24]}.done"


def warm_up(module_name: str, csv_path: str, gfx=None, cu_num=None) -> None:
    """Build the AOT entries of the rows of ``csv_path`` for the arch ``gfx``
    and CU count ``cu_num`` (the current GPU's by default; module doc), once
    per process. ``module_name`` is the replay module of the table."""
    if not enabled():
        return
    key = (module_name, csv_path, gfx, cu_num)
    if key in _done:
        return
    with _lock:
        if key in _done:
            return
        try:
            _warm_up(module_name, csv_path, gfx, cu_num)
        except Exception as error:  # noqa: BLE001  launches build what they miss
            logger.warning(
                f"FlyDSL AOT warm-up of {csv_path} failed: "
                f"{type(error).__name__}: {error}"
            )
        _done.add(key)


def _warm_up(module_name: str, csv_path: str, gfx, cu_num) -> None:
    from flydsl.utils import env as fly_env

    from .aot_cache import _cu_num, _file_lock, _target_arch, cache_root

    if fly_env.compile.compile_only or not os.path.isfile(csv_path):
        return
    arch = gfx or _target_arch()
    only = [f"cu_num={_cu_num() if cu_num is None else int(cu_num)}"]
    stamp = _stamp(module_name, csv_path, [arch, *only])
    if stamp.exists():
        return
    with _file_lock(stamp.with_suffix(".lock")):
        if stamp.exists():  # another process built it while this one waited
            return
        command = [sys.executable, "-m", module_name, "--csv", csv_path]
        command += ["--rows-only", "--only", *only]
        env = dict(os.environ)
        env.update(
            {
                "GPU_ARCHS": arch,
                "AITER_FLYDSL_AOT_CACHE_DIR": str(cache_root()),
                ENV: "0",
            }
        )
        log = stamp.with_suffix(".log")
        started = time.time()
        timeout = float(os.environ.get(_TIMEOUT_ENV, "1800"))
        logger.info(f"FlyDSL AOT warm-up: {' '.join(command)}")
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
        if code != 0:
            logger.warning(
                f"FlyDSL AOT warm-up of {csv_path} for {arch} {only[0]} failed "
                f"({code}) after {took:.1f} s, see {log}"
            )
            return
        stamp.write_text(" ".join(command) + "\n")
        logger.info(
            f"FlyDSL AOT warm-up of {csv_path} for {arch} {only[0]}: {took:.1f} s"
        )
