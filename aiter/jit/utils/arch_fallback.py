# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Rebuild prebuilt modules without the GPU_ARCHS they do not support.

A module that fails to build for all of GPU_ARCHS is built for each arch on its
own, in parallel. The archs that pass are then built together into one .so. An
arch for which every kernel is empty counts as unsupported too. The build
decides what a module supports, so there is no list to maintain.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

if __package__:
    from .device_kernels import archs_without_kernels
else:  # The CPU-only tests load these modules directly.
    from device_kernels import archs_without_kernels

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_FAILED_ARCH_RE = re.compile(
    r"errors? generated when compiling for (gfx[0-9a-z]+(?:-[0-9a-z]+)*)"
)
_LOG_TAIL_LINES = 40

# Written next to core.py, which reads it to reject an unsupported arch at once.
RECORD_NAME = "unsupported_archs.json"
COMPILE_ERROR = "it does not compile"
NO_KERNELS = "all its kernels are empty"


class Build(NamedTuple):
    ok: bool
    log: str


class Module(NamedTuple):
    archs: list[str]  # what the installed .so has
    unsupported: dict[str, str]  # arch -> reason


# (module name, archs, output directory) -> result. A successful build leaves
# <module name><lib_ext> in the output directory.
BuildFn = Callable[[str, list[str], str], Build]
# .so path -> number of kernels that do any work.
CountFn = Callable[[str], int]


def split_archs(value: str) -> list[str]:
    """Split a ';'-separated arch list, dropping blanks and duplicates."""
    return list(dict.fromkeys(a.strip() for a in value.split(";") if a.strip()))


def archs_with_errors(log: str) -> set[str]:
    """Return the archs that clang reports errors for.

    This can be incomplete: clang stops at the first arch that fails, and
    backend errors do not name the arch.
    """
    return set(_FAILED_ARCH_RE.findall(_ANSI_RE.sub("", log)))


def build_in_subprocess(
    name: str, archs: list[str], out_dir: str, env: dict[str, str]
) -> Build:
    """Build one module in its own process, because GPU_ARCHS is process-wide."""
    aiter_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    path = [os.path.dirname(aiter_dir), env.get("PYTHONPATH", "")]
    proc = subprocess.run(
        [sys.executable, "-m", "jit.utils.prebuild", name],
        cwd=aiter_dir,
        env={
            **env,
            "GPU_ARCHS": ";".join(archs),
            "AITER_JIT_DIR": out_dir,
            "PYTHONPATH": os.pathsep.join(p for p in path if p),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    return Build(proc.returncode == 0, proc.stdout)


def _install(so_path: str, install_dir: str) -> None:
    """Replace atomically, so an interrupted copy is never packaged."""
    target = os.path.join(install_dir, os.path.basename(so_path))
    shutil.copy2(so_path, target + ".tmp")
    os.replace(target + ".tmp", target)


def build_and_install(
    name: str, archs: list[str], build: BuildFn, install_dir: str, lib_ext: str
) -> str | None:
    """Build one module for ``archs`` only; return the log if that fails."""
    with tempfile.TemporaryDirectory(prefix="aiter_arch_") as out_dir:
        result = build(name, archs, out_dir)
        if not result.ok:
            return result.log
        _install(os.path.join(out_dir, name + lib_ext), install_dir)
    return None


def _build_passing_archs(name, archs, passing, first_log, build, work_dir):
    """Build one .so for the archs that pass; return (archs, .so dir, log).

    ``first_log`` is None for a module that was not built for each arch.
    """
    if len(passing) == 1 and first_log is not None:
        return passing, os.path.join(work_dir, name, passing[0]), ""

    remaining = passing
    if passing == archs:
        # Every arch builds on its own, but not together. Drop the archs that
        # the first log names; if it names none, that failure may be transient.
        bad = archs_with_errors(first_log)
        remaining = [a for a in archs if a not in bad] or archs

    while True:
        out_dir = os.path.join(work_dir, name, "+".join(remaining))
        result = build(name, remaining, out_dir)
        if result.ok:
            return remaining, out_dir, ""
        bad = archs_with_errors(result.log)
        kept = [a for a in remaining if a not in bad]
        if not kept or kept == remaining:
            return [], None, result.log
        remaining = kept


def rebuild_modules(
    failures: dict[str, str],
    empty: dict[str, list[str]],
    archs: list[str],
    build: BuildFn,
    count: CountFn,
    install_dir: str,
    lib_ext: str,
    workers: int,
    required: list[str] = (),
) -> dict[str, Module]:
    """Rebuild each module for the archs it supports.

    ``failures`` maps a module to the log of its failed build for all of
    ``archs``. ``empty`` maps a module that did build to the archs for which it
    has only empty kernels. Raises RuntimeError when a module builds for no
    arch, which points to a broken source or environment, or when it does not
    compile for a ``required`` arch.
    """
    done: dict[str, Module] = {}
    fatal: dict[str, str] = {}

    def missing_required(name, have, no_kernels):
        missing = [
            a for a in archs if a in required and a not in have and a not in no_kernels
        ]
        if missing:
            fatal[name] = f"does not build for required {';'.join(missing)}"
        return bool(missing)

    with (
        tempfile.TemporaryDirectory(prefix="aiter_arch_") as work_dir,
        ThreadPoolExecutor(max_workers=max(1, workers)) as pool,
    ):

        def probe(task):
            name, arch = task
            out_dir = os.path.join(work_dir, name, arch)
            result = build(name, [arch], out_dir)
            shutil.rmtree(os.path.join(out_dir, "build"), ignore_errors=True)
            kernels = count(os.path.join(out_dir, name + lib_ext)) if result.ok else 0
            return result, kernels

        tasks = [(name, arch) for name in failures for arch in archs]
        probes = dict(zip(tasks, pool.map(probe, tasks)))

        unsupported = {n: dict.fromkeys(a, NO_KERNELS) for n, a in empty.items()}
        for name in failures:
            passing = {a: probes[name, a][1] for a in archs if probes[name, a][0].ok}
            unsupported[name] = {
                **{a: COMPILE_ERROR for a in archs if a not in passing},
                **dict.fromkeys(archs_without_kernels(passing), NO_KERNELS),
            }
            if not passing:
                log = probes[name, archs[0]][0].log
                tail = "\n".join(log.splitlines()[-_LOG_TAIL_LINES:])
                fatal[name] = f"does not build for any arch\n{tail}"
            else:
                missing_required(name, passing, [])

        def pack(name):
            bad = unsupported[name]
            no_kernels = [a for a in bad if bad[a] == NO_KERNELS]
            have, so_dir, log = _build_passing_archs(
                name,
                archs,
                [a for a in archs if a not in bad],
                failures.get(name),
                build,
                work_dir,
            )
            if not have:
                tail = "\n".join(log.splitlines()[-_LOG_TAIL_LINES:])
                fatal[name] = f"does not build for the archs that pass alone\n{tail}"
            elif not missing_required(name, have, no_kernels):
                _install(os.path.join(so_dir, name + lib_ext), install_dir)
                done[name] = Module(have, bad)
            shutil.rmtree(os.path.join(work_dir, name), ignore_errors=True)

        list(pool.map(pack, [n for n in unsupported if n not in fatal]))

    if fatal:
        details = "\n".join(f"{name}: {why}" for name, why in sorted(fatal.items()))
        raise RuntimeError(
            f"[aiter] {len(fatal)} module(s) failed to build:\n{details}"
        )
    return done


def write_record(modules: dict[str, Module], install_dir: str) -> None:
    """Record the unsupported archs of each module for the loader in core.py."""
    record = {n: m.unsupported for n, m in sorted(modules.items()) if m.unsupported}
    if record:
        with open(os.path.join(install_dir, RECORD_NAME), "w") as f:
            json.dump(record, f, indent=2)


def format_summary(modules: dict[str, Module], archs: list[str]) -> str:
    """Describe the modules that were built without some of ``archs``."""
    lines = []
    for name, module in sorted(modules.items()):
        skipped = [
            f"{a} ({module.unsupported.get(a, 'fails only with the other archs')})"
            for a in archs
            if a not in module.archs
        ]
        if skipped:
            lines.append(
                f"  {name}: has {';'.join(module.archs)}, skipped {', '.join(skipped)}"
            )
    if not lines:
        return ""
    header = f"[aiter] {len(lines)} module(s) built without some GPU_ARCHS:"
    return "\n".join([header, *lines])
