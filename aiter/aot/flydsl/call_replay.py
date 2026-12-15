#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Replay a call signature (``aiter.aot.flydsl.call_warm_up``) to build its
FlyDSL AOT entries::

    python -m aiter.aot.flydsl.call_replay --arch <gfx> --cu-num <cu> \\
        --results <file> --spec <signature file>

Each signature's entry is called under ``dry_run`` on tensors remade from the
signature, at every token count M the runtime may tell apart
(:func:`token_points`, then bisection where neighbouring M request different
kernels). The entries named are then built by workers; the replay only fills the AOT
cache (``ENTRIES_ONLY_ENV``). A ValueError,
RuntimeError or NotImplementedError that a ``raise`` statement of aiter's
host code raises at an M (the runtime refusing that call) skips that M;
anything else fails the replay (not stamped), also the same errors raised by
C/C++ code (a pybind or ctypes op, torch) or the replay machinery.
"""

from __future__ import annotations

import argparse
import contextlib
import dis
import itertools
import json
import os
import sys
import time
import traceback
from collections import Counter

from aiter.aot.flydsl.common import (
    _lean_fork_parent,
    check_replay_process,
    get_max_workers,
    run_jobs_parallel,
)

# The signature this process replays (forked workers inherit it), and the
# tuned tables / aiter sources its processes read so far.
_SIG = None
_ENTRY = None
_ARCH = None
_CU = None
_READS: dict = {}
_SOURCES: set = set()
_STARTED = [0.0]


def _config_reads() -> dict:
    """{(env_name, default_file, tuned_file_name): file} of every tuned table
    ``AITER_CONFIGS`` looked up in this process (a call replay's stamp hashes
    them). Recording starts at the first call: it wraps ``get_config_file``
    on the instance, in the replay process only, so that no other process
    pays for it."""
    from aiter.jit.core import AITER_CONFIGS

    reads = AITER_CONFIGS.__dict__.get("_replay_reads")
    if reads is None:
        reads = {}
        lookup = AITER_CONFIGS.get_config_file

        def get_config_file(env_name, default_file, tuned_file_name):
            path = lookup(env_name, default_file, tuned_file_name)
            reads[(env_name, default_file, tuned_file_name)] = path
            return path

        # Callers clear the lookups' cache through the instance as well.
        get_config_file.cache_clear = lookup.cache_clear
        get_config_file.cache_info = lookup.cache_info
        AITER_CONFIGS.get_config_file = get_config_file
        AITER_CONFIGS._replay_reads = reads
    return reads


def _worker_deps() -> dict:
    """What a worker read and imported beyond its parent."""
    from aiter.aot.flydsl.aot_warm_up import imported_sources

    reads = _config_reads()
    return {
        "reads": [
            [list(config), path]
            for config, path in reads.items()
            if _READS.get(config) != path
        ],
        "sources": [s for s in imported_sources() if s not in _SOURCES],
    }


def _note_deps() -> None:
    from aiter.aot.flydsl.aot_warm_up import imported_sources

    _READS.update(_config_reads())
    _SOURCES.update(imported_sources())


def _merge_deps(result: dict) -> None:
    for config, path in result.get("reads", ()):
        _READS[tuple(config)] = path
    _SOURCES.update(result.get("sources", ()))


# A GEMM picks kernels by M's tile counts (not monotonic in M), so its replay
# (``Entry.tiles``) names every 16-row edge up to _TILE_DENSE and every
# 256-row edge up to _TILE_FAR (two rounds of 256 CUs).
_TILE = 16
_TILE_DENSE = 16384
_TILE_FAR = 2 * 256 * 256


def _tuned_tokens(tables, sizes=None) -> set:
    """The M/token values of the rows of ``tables``, keeping only rows whose
    N/K match a dimension in ``sizes`` (K may be packed 2 per byte)."""
    import csv

    def of_the_call(row) -> bool:
        if sizes is None:
            return True
        for column, packed in (("N", 1), ("n", 1), ("K", 2), ("k", 2)):
            try:
                size = int(float(row[column]))
            except (KeyError, TypeError, ValueError):
                continue
            if size not in sizes and (
                packed == 1 or size % 2 or size // 2 not in sizes
            ):
                return False
        return True

    tokens = set()
    for path in tables:
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(ln for ln in f if not ln.startswith("#")):
                    if not of_the_call(row):
                        continue
                    for column in ("M", "m", "token"):
                        try:
                            tokens.add(int(float(row[column])))
                        except (KeyError, TypeError, ValueError):
                            pass
        except OSError:
            pass
    return tokens


def _sizes(signature) -> set:
    """Every dimension of every tensor of the call."""
    from aiter.aot.flydsl.call_signature import TensorSpec

    return {
        size
        for _, spec in signature.args
        if isinstance(spec, TensorSpec)
        for size in spec.shape
        if size is not None
    }


def _factors(signature) -> set:
    """The ``TokenMultiple`` factors (other than 1) of the call."""
    from aiter.aot.flydsl.call_signature import DictSpec, SeqSpec, TokenMultiple

    factors, specs = set(), [spec for _, spec in signature.args]
    while specs:
        spec = specs.pop()
        if isinstance(spec, TokenMultiple):
            factors.add(spec.factor)
        elif isinstance(spec, SeqSpec):
            specs += spec.items
        elif isinstance(spec, DictSpec):
            specs += [v for _, v in spec.items]
    factors.discard(1)
    return factors


def token_points(
    captured: int | None,
    bound: int,
    tables=(),
    tiles: bool = False,
    sizes=None,
    factors=(),
) -> list:
    """The M a call is replayed at first: 0..16, powers of two and their
    neighbours, tuned-table/padding/policy edges (also divided by
    ``factors``), tile edges with ``tiles``, and the captured M."""
    points = set(range(17))
    power = 16
    while power <= bound:
        points.update((power - 1, power, power + 1))
        power *= 2
    edges = list(_tuned_tokens(tables, sizes))
    try:
        from aiter.moev2.shapes import _PADDED_M_TIERS

        edges += list(_PADDED_M_TIERS)
    except ImportError:
        pass
    try:
        from aiter.moev2.policy import activation_dtype_bounds

        edges += [int(b) for b in activation_dtype_bounds()]
    except (ImportError, TypeError, ValueError):
        pass
    edges += [edge // factor for edge in edges for factor in factors]
    if tiles:
        edges += range(_TILE, min(bound, _TILE_DENSE) + 1, _TILE)
        edges += range(_TILE_DENSE, min(bound, _TILE_FAR) + 1, 256)
    for edge in edges:
        points.update((edge - 1, edge, edge + 1))
    if captured is not None:
        points.add(int(captured))
    top = max(bound, captured or 0)
    return sorted(p for p in points if 0 <= p <= top)


# Host queries of the live device, which a replay hides. Their arguments do
# not depend on M, so the process that waits for the replay asks them on its
# device for the call (``Entry.probes``, e.g. :func:`moe_probe_answers`) and
# the replay answers from what it was given (``_PROBE_ANSWERS``).
# ``fmoe_fp8_blockscale_g1u1_has_kernel(activation, xbf16, block_m,
# inter_dim, model_dim)`` asks the asm MoE module whether its kernel table
# has a kernel for the arch and shape (legacy fused_moe's and moev2's 1-stage
# blockscale choice).
_BLOCKSCALE_PROBE = "fmoe_fp8_blockscale_g1u1_has_kernel"
_DEVICE_PROBES = (("aiter", _BLOCKSCALE_PROBE),)
# (probe, args) -> the answer of the waiting process's device. The replay
# process runs this file as ``__main__``, while ``Entry.context`` resolves
# :func:`host_context` in ``aiter.aot.flydsl.call_replay``: the answers are
# set on that module (:func:`_shared`).
_PROBE_ANSWERS: dict = {}


def _shared():
    """This module as imported, also where the replay runs it as __main__."""
    import importlib

    return importlib.import_module("aiter.aot.flydsl.call_replay")


class UnansweredProbe(RuntimeError):
    """A replay asked a device probe with arguments the waiting process did
    not answer: the replay fails rather than guess."""


def moe_probe_answers(signature) -> list:
    """``Entry.probes`` of the MoE entries, run in the waiting process on
    its device: [[probe, args, answer], ...] for the call's dims. Only a
    call of the FP8 blockscale quant type (``per_1x128``, the only one whose
    dispatch asks) is answered, for both values of ``xbf16``."""
    import aiter
    from aiter import QuantType
    from aiter.aot.flydsl.call_signature import remake
    from aiter.moev2.policy import quant_remap
    from aiter.moev2.segments.defaults import BLOCK_SIZE_M
    from aiter.moev2.shapes import get_inter_dim

    def value(name):
        given = remake(dict(signature.args)[name])
        return int(getattr(given, "value", given))

    quant = QuantType(value("quant_type"))
    if quant_remap.get(quant, quant) != QuantType.per_1x128:
        return []
    args = dict(signature.args)
    _, model_dim, inter_dim = get_inter_dim(args["w1"].shape, args["w2"].shape)
    answers = []
    for xbf16 in (0, 1):
        asked = [value("activation"), xbf16, int(BLOCK_SIZE_M), inter_dim, model_dim]
        answer = aiter.fmoe_fp8_blockscale_g1u1_has_kernel(*asked)
        answers.append([_BLOCKSCALE_PROBE, asked, int(answer)])
    return answers


def _answered(name: str):
    def probe(*args):
        asked = (name, tuple(int(a) for a in args))
        try:
            return _PROBE_ANSWERS[asked]
        except KeyError:
            raise UnansweredProbe(
                f"{name}{asked[1]} was not answered by the waiting process "
                f"(it answered {sorted(_PROBE_ANSWERS) or 'none'})"
            ) from None

    return probe


@contextlib.contextmanager
def host_context():
    """``Entry.context`` of GEMM/MoE calls: device queries stood in."""
    import importlib
    from unittest import mock

    from aiter.aot.flydsl.moe import _without_device_queries

    with contextlib.ExitStack() as stack:
        stack.enter_context(_without_device_queries())
        for module, name in _DEVICE_PROBES:
            stack.enter_context(
                mock.patch.object(
                    importlib.import_module(module), name, _answered(name)
                )
            )
        yield


@contextlib.contextmanager
def mega_moe_context():
    """``Entry.context`` of MegaMoE: mori's shmem faked."""
    import torch

    from aiter.aot.flydsl.mega_moe import _fake_shmem

    with _fake_shmem(torch.device("cuda", 0)):
        yield


def load_mega_moe(instance) -> None:
    """Request every kernel a MegaMoE instance may launch (``Entry.load``)."""
    import torch

    instance.preload_aot_bundles()
    # Plus the input quant kernel, which preload_aot_bundles() leaves out.
    instance.quantize(
        torch.empty((2, instance.model_dim), dtype=torch.bfloat16, device="cuda")
    )


def _run(signature, m) -> None:
    """One call of the signature at M = ``m`` (an instance: made and loaded)."""
    from aiter.aot.flydsl.call_signature import remake_call, resolve
    from aiter.aot.flydsl.call_warm_up import ENTRIES, target_of

    entry = ENTRIES[signature.entry]
    target = target_of(signature.entry)
    kwargs = remake_call(signature, m)
    if entry.kind == "instance":
        resolve(entry.load)(target(**kwargs))
        return
    target(**kwargs)


_REFUSED = "refused"  # the runtime refuses this M
_FAILED = "failed"  # the replay itself broke
# Built-in errors aiter's host code raises for a call it does not take: a
# skip of that M. The same types raised anywhere else (FakeTensor limits,
# torch internals, C/C++ ops, the dry run's own mocks) are the replay breaking.
_REFUSALS = (ValueError, RuntimeError, NotImplementedError)
# Not host code: the replay machinery, and the op-call machinery whose
# ``raise`` passes on what a C/C++ op reported.
_NOT_HOST = ("aiter.aot.", "aiter.jit.")
_RAISES = frozenset({"RAISE_VARARGS", "RERAISE"})


def _raised_in_aiter(error: BaseException) -> bool:
    """Whether a ``raise`` statement of aiter host code raised ``error``: its
    innermost frame is an aiter module outside ``_NOT_HOST``, stopped at a
    raise. An error that C/C++ code raised (a pybind or ctypes op, a torch
    builtin) leaves that frame stopped at the call instead, which is a
    failure: such an error says nothing of the call being refused."""
    tb = error.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    module = tb.tb_frame.f_globals.get("__name__", "")
    if not module.startswith("aiter.") or module.startswith(_NOT_HOST):
        return False
    for instruction in dis.get_instructions(tb.tb_frame.f_code):
        if instruction.offset == tb.tb_lasti:
            return instruction.opname in _RAISES
    return False


def _verdict(error: BaseException) -> str:
    from torch._subclasses import fake_tensor

    from aiter.aot.flydsl.dry_run import GpuRuntimeReached, OtherBackend

    if isinstance(
        error,
        (
            _shared().UnansweredProbe,
            # Triton's launches do nothing in a call replay (skip_triton): one
            # that still reaches its driver ended the call before the FlyDSL
            # launches after it, which would go unnamed.
            OtherBackend,
            GpuRuntimeReached,
            fake_tensor.DataDependentOutputException,
            fake_tensor.DynamicOutputShapeException,
            fake_tensor.UnsupportedOperatorException,
        ),
    ):
        return _FAILED
    if isinstance(error, _REFUSALS) and _raised_in_aiter(error):
        return _REFUSED
    return _FAILED


def _replay_point(m=None, only=None, share=None) -> dict:
    """Replay at ``m``: name its entries, or build ``only`` / a ``share``."""
    from aiter.aot.flydsl.aot_cache import build_only, build_share, requested_entries
    from aiter.aot.flydsl.call_signature import resolve
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.aot.flydsl.replay import requested_kernels

    signature = _SIG
    device = dict(signature.device)
    result = {"m": m, "compile_time": None}
    started = time.time()
    if share is not None:
        collect = build_share(*share)
    elif only is not None:
        collect = build_only({tuple(item) for item in only})
    else:
        collect = requested_entries()
    entries = kernels = None
    try:
        with (
            requested_kernels() as kernels,
            collect as entries,
            contextlib.ExitStack() as stack,
        ):
            stack.enter_context(
                dry_run(
                    _ARCH,
                    _CU,
                    name=device.get("name"),
                    python_ops=True,
                    skip_triton=True,
                )
            )
            if _ENTRY.context:
                stack.enter_context(resolve(_ENTRY.context)())
            _run(signature, m)
    except Exception as error:  # noqa: BLE001  judged by its verdict
        verdict = _verdict(error)
        result["error"] = f"{type(error).__name__}: {error}"
        result["fatal"] = verdict == _FAILED
        if result["fatal"]:
            frames = traceback.extract_tb(error.__traceback__)
            at = frames[-1] if frames else None
            if at is not None:
                result["error"] += f" (at {at.filename}:{at.lineno} in {at.name})"
        if os.environ.get("AITER_FLYDSL_AOT_TRACEBACK") == "1":
            traceback.print_exc()
    if "error" not in result:
        result["kernels"] = sorted(str(k) for k in kernels or ())
    # (Also what was requested before a refusal.)
    result["entries"] = sorted(list(e) for e in (entries or ()))
    result["absent"] = sorted(list(e) for e in getattr(entries, "absent", ()))
    result["compile_time"] = time.time() - started
    if only is not None or share is not None:
        result.update(_worker_deps())  # a worker of its own
    return result


def _identity(result: dict):
    if "error" in result:
        return None
    return (
        frozenset(tuple(e) for e in result["entries"]),
        frozenset(result["kernels"]),
    )


_BATCH = 16  # token counts a naming worker is forked for, at least


def _name_batch(ms=()) -> dict:
    named = [_replay_point(m) for m in ms]
    return {"named": named, "compile_time": 0.0, **_worker_deps()}


def _name_points(points: list) -> dict:
    """Name ``points`` in batches per worker; a dead batch is retried one M
    per worker."""
    workers = get_max_workers(-(-len(points) // _BATCH), "fork")
    batches = [points[i::workers] for i in range(min(workers, len(points)))]
    named, alone = {}, []
    jobs = [{"ms": batch} for batch in batches]
    for batch, result in zip(batches, run_jobs_parallel(_name_batch, jobs)):
        if result.get("compile_time") is None:
            alone += batch
        else:
            _merge_deps(result)
            named.update(zip(batch, result["named"]))
    jobs = [{"ms": [m]} for m in alone]
    for m, result in zip(alone, run_jobs_parallel(_name_batch, jobs)):
        if result.get("compile_time") is None:
            named[m] = {"m": m, "error": "the worker died", "fatal": True}
        else:
            _merge_deps(result)
            named[m] = result["named"][0]
    return named


# Token counts one bisection may name at most.
_PAIR_POINTS = 1024


def _pairs(named: dict) -> list:
    """Neighbouring named M (with M between) whose requests differ."""
    told = sorted(m for m, r in named.items() if m is not None and not r.get("fatal"))
    return [
        (low, high)
        for low, high in itertools.pairwise(told)
        if high - low >= 2 and _identity(named[low]) != _identity(named[high])
    ]


def _bisect_pair(low: int, high: int, name, named: dict) -> bool:
    """Bisect ``low..high`` to every M where the request changes; False when
    capped at ``_PAIR_POINTS``."""

    def identity(m):
        if m not in named:
            named[m] = name(m)
        return _identity(named[m])

    start, pairs = len(named), [(low, high)]
    while pairs:
        low, high = pairs.pop()
        if high - low < 2 or identity(low) == identity(high):
            continue
        if len(named) - start >= _PAIR_POINTS:
            return False
        middle = (low + high) // 2
        identity(middle)
        pairs += [(low, middle), (middle, high)]
    return True


def _bisect(pairs=()) -> dict:
    """:func:`_bisect_pair` of each of ``pairs``, in one worker."""
    named, capped = {}, False
    for low, high in pairs:
        capped |= not _bisect_pair(low, high, _replay_point, named)
    return {
        "named": list(named.items()),
        "capped": capped,
        "compile_time": 0.0,
        **_worker_deps(),
    }


def _bisect_points(named: dict) -> bool:
    """Bisect every pair of ``named`` in workers; False if one was capped."""
    pairs = _pairs(named)
    workers = get_max_workers(len(pairs), "fork")
    jobs = [{"pairs": pairs[i::workers]} for i in range(min(workers, len(pairs)))]
    capped = False
    for job, result in zip(jobs, run_jobs_parallel(_bisect, jobs)):
        if result.get("compile_time") is None:
            low = job["pairs"][0][0]
            named[low] = {"m": low, "error": "a bisection's worker died", "fatal": True}
            continue
        capped |= result["capped"]
        _merge_deps(result)
        named.update((m, r) for m, r in result["named"])
    return not capped


def _absent(named: dict) -> dict:
    """Entries with no object on disk -> the first M requesting them."""
    first = {}
    for m in sorted(named, key=lambda v: (v is None, v)):
        for entry in named[m].get("absent", ()):
            first.setdefault(tuple(entry), m)
    return first


_INSTANCE_SHARES = 32


def _build_instance() -> dict:
    """Build an instance entry: workers each make it and build a share."""
    shares = get_max_workers(_INSTANCE_SHARES, "fork")
    jobs = [{"share": [index, shares]} for index in range(shares)]
    named = {"m": None, "entries": set(), "kernels": [], "compile_time": 0.0}
    for result in run_jobs_parallel(_replay_point, jobs):
        if result.get("compile_time") is None:
            result = {"error": "a share's worker failed", "fatal": True}
        _merge_deps(result)
        if "error" in result:
            named.update(error=result["error"], fatal=result.get("fatal", False))
        named["entries"].update(map(tuple, result.get("entries", ())))
    named["entries"] = sorted(named["entries"])
    return {None: named}


def _set_probe_answers(probes) -> None:
    answers = _shared()._PROBE_ANSWERS
    answers.clear()
    answers.update(((name, tuple(args)), answer) for name, args, answer in probes)


def replay(signature, arch: str, cu_num: int, probes=()) -> tuple:
    """Replay ``signature``, its device probes answered by ``probes``
    ([probe, args, answer], from ``Entry.probes``): (exit status, what the
    replay depended on)."""
    global _SIG, _ARCH, _CU, _ENTRY
    import importlib

    from aiter.aot.flydsl import aot_warm_up
    from aiter.aot.flydsl.call_signature import resolve
    from aiter.aot.flydsl.call_warm_up import ENTRIES

    _config_reads()
    importlib.import_module(signature.module)  # which declares the entry
    entry = ENTRIES[signature.entry]
    _SIG, _ARCH, _CU, _ENTRY = signature, arch, cu_num, entry
    _set_probe_answers(probes)
    started = _STARTED[0] = time.time()
    print(f"[aiter] FlyDSL call replay {arch} cu_num={cu_num}: {signature.describe()}")
    ok = False
    try:
        if entry.prepare:
            resolve(entry.prepare)(arch, cu_num)
        with _lean_fork_parent("fork"):
            ok = _replay(signature, entry)
    finally:
        _note_deps()
    # The files the call itself names (a metadata config).
    named = [
        spec
        for _, spec in signature.args
        if isinstance(spec, str) and os.path.isfile(spec)
    ]
    deps = aot_warm_up.replay_deps(_SOURCES, dict(_READS), named)
    print(
        f"[aiter] FlyDSL call replay {'done' if ok else 'FAILED'} in "
        f"{time.time() - started:.1f} s ({len(deps['sources'])} sources, "
        f"{len(deps['tables'])} tables)",
        flush=True,
    )
    return (0 if ok else 1), deps


def _read_tables() -> set:
    _note_deps()
    return set(_READS.values())


def _replay(signature, entry) -> bool:
    if entry.kind != "instance":
        # The captured M first, here: workers inherit what it loaded. Then
        # every M the runtime may tell apart, until no new table is read.
        named = {signature.m: _replay_point(signature.m)}
        _note_deps()
        tables: set = set()
        while True:
            read = _read_tables()
            if read <= tables and len(named) > 1:
                break
            tables = read
            points = token_points(
                signature.m,
                signature.max_m,
                tables=sorted(tables),
                tiles=entry.tiles,
                sizes=_sizes(signature),
                factors=_factors(signature),
            )
            new = [m for m in points if m not in named]
            # A GEMM (tiles) names every tile edge up to max_m: some 4,400
            # points at the default bound, against some 65 without.
            print(
                f"[aiter] FlyDSL call replay: naming {len(new)} token counts "
                f"(max_m={signature.max_m}, tiles={entry.tiles}, "
                f"{len(tables)} tables)",
                flush=True,
            )
            named.update(_name_points(new))
        absent = None
        capped = not _bisect_points(named)
    else:
        _note_deps()
        named, absent, capped = _build_instance(), {}, False
    fatal = [r for r in named.values() if r.get("fatal")]
    captured = named.get(signature.m if entry.kind != "instance" else None)
    if captured is not None and "error" in captured and not captured.get("fatal"):
        fatal.append(captured)
    refused = Counter(
        r["error"] for r in named.values() if "error" in r and not r.get("fatal")
    )
    covered = {tuple(e) for r in named.values() for e in r.get("entries", ())}
    if absent is None:
        absent = _absent(named)
    print(
        f"[aiter] FlyDSL call replay: {len(named)} token counts, "
        f"{len(covered)} entries, {len(absent)} to build "
        f"({time.time() - _STARTED[0]:.1f} s)",
        flush=True,
    )
    # Build each absent entry once, then name one M per distinct request set
    # (and the builders) again: what is still absent is built again.
    errors = []
    for _ in range(3):
        if not absent:
            break
        builds = [
            {"m": m, "only": [list(e)]} for e, m in sorted(absent.items(), key=repr)
        ]
        for job, result in zip(builds, run_jobs_parallel(_replay_point, builds)):
            if result.get("compile_time") is None:
                errors.append((job, "the worker died"))
            else:
                _merge_deps(result)
        again = {
            frozenset(tuple(e) for e in r.get("entries", ())): m
            for m, r in named.items()
        }
        again = sorted(
            {*again.values(), *absent.values()}, key=lambda m: (m is None, m)
        )
        named.update(_name_points(again))
        absent = _absent({m: named[m] for m in again})
        fatal += [named[m] for m in again if named[m].get("fatal")]
    for reason, count in refused.most_common(10):
        print(f"  [REFUSED] {count} token count(s): {reason}", flush=True)
    if capped:
        print(
            f"  [FAIL] a bisection stopped at {_PAIR_POINTS} token counts: some "
            f"launch requests a kernel of its own at every M",
            flush=True,
        )
    for result in fatal:
        print(f"  [FAIL] M={result.get('m')}: {result.get('error')}", flush=True)
    for job, error in errors[:10]:
        print(
            f"  [FAIL] build of {job['only'][0]} at M={job['m']}: {error}", flush=True
        )
    for (name, digest), m in list(absent.items())[:10]:
        print(
            f"  [MISSING] {name}/{digest} (M={m}): not on disk after the replay",
            flush=True,
        )
    return not (fatal or errors or absent or capped)


def _deps_so_far() -> dict | None:
    """Deps so far, for a signature that failed early."""
    try:
        from aiter.aot.flydsl import aot_warm_up

        _note_deps()
        return aot_warm_up.replay_deps(_SOURCES, dict(_READS))
    except Exception:  # noqa: BLE001  nothing to record
        return None


def _answer(results: str | None, answer: dict) -> None:
    """Write the answer atomically."""
    if results is None:
        return
    tmp = f"{results}.tmp"
    with open(tmp, "w") as f:
        json.dump(answer, f)
    os.replace(tmp, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="the call signature file (JSON)")
    parser.add_argument(
        "--results",
        help="where the exit status and dependencies are written (JSON)",
    )
    parser.add_argument("--arch", required=True)
    parser.add_argument("--cu-num", type=int, required=True)
    args = parser.parse_args()
    os.environ["AITER_FLYDSL_AOT_ENTRIES_ONLY"] = "1"  # aot_cache.ENTRIES_ONLY_ENV
    check_replay_process(args.arch)
    from aiter.aot.flydsl.call_signature import CallSignature

    started = time.time()
    try:
        with open(args.spec) as f:
            data = json.load(f)
        signature = CallSignature.from_json(data)
        code, deps = replay(signature, args.arch, args.cu_num, data.get("probes", ()))
    except Exception:  # noqa: BLE001  the replay's failure
        traceback.print_exc()
        code, deps = 1, _deps_so_far()
    sys.stdout.flush()
    seconds = time.time() - started
    _answer(args.results, {"code": code, "deps": deps, "seconds": seconds})
    # Skip torch teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
