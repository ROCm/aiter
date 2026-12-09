#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The replay of a call signature (``aiter.ops.flydsl.call_warm_up``).

The runtime's warm-up of an entry call runs::

    python -m aiter.aot.flydsl.call_replay --arch <gfx> --cu-num <cu> \\
        --entries-only --spec <signature file>

(through ``aot_warm_up_child.py``, with ``replay_env``: the GPUs hidden,
``AITER_AOT_REPLAY=1``), or with ``--serve`` in place of ``--spec`` one
signature after another (:func:`serve`: a process's replay server). It
calls the function the entry's wrapper wraps -- the same the caller called,
not a copy of its logic -- inside :func:`aiter.aot.flydsl.dry_run.dry_run`,
on FakeTensors remade from the signature, so the runtime's own host code
looks its tables up and picks its kernels.

A call entry (``fused_moe``, a GEMM, ...) is replayed at every token count M
the runtime may tell apart (:func:`token_points`): each M from 0 to 16, each
power of two up to the bound and its neighbours, the runtime's own
boundaries (the token counts the rows of the entry's tuned tables are tuned
at, the tiers of ``get_padded_M``, the activation-dtype bounds of
``policy.activation_dtype_bounds``) and the captured M. Where two
neighbouring M request different kernels, the M between them are bisected
until every M at which the request changes is found (each choice the
runtime makes from M is monotonic in M between two of those boundaries). A
GEMM picks kernels by M's tile counts, which is not monotonic so
(``Entry.tiles``): every tile edge is named instead. The bound is
``AITER_FLYDSL_AOT_WARM_UP_MAX_M`` (default ``8 * 131072``): the last tier
of ``get_padded_M`` serves every M above it with the rows tuned at 131072,
so above it only M-dependent launch geometry changes, which the powers of
two up to eight times the tier and the bisection between them reach; no
deployment profile of aiter's tables passes more tokens a rank. An M the
runtime refuses (it raises) requests nothing and bounds no bisection.

An instance entry (``MegaMoEV2``) is constructed from the signature and
loads every kernel it may launch (``preload_aot_bundles``, ``quantize``), in
workers that each build a share of them (``aot_cache.build_share``).

Each M of a call entry is first only named (``aot_cache.requested_entries``:
host code, no trace; the captured M in this process, whose workers then
inherit the tables it read, the others in batches), with the entries that
have no object on disk for its arguments; then each such entry is built by
one worker, which replays the first M that lacks it and builds that entry
alone (``aot_cache.build_only``), and every M is named again (an object
bakes the constexpr values of the M that built it). The replay fails (and
is not stamped) where the captured call itself fails, where an M raises
what is no refusal of the runtime's (:func:`_verdict`), or where an
entry it named has no object for some M at the end: an export that failed
is not taken for a warm-up. An M the runtime refuses still builds what it
requested before it raised. A bisection stops at ``_PAIR_POINTS`` token
counts (a warning).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import pickle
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
from aiter.ops.flydsl.call_warm_up import max_m

# The signature this process replays: forked workers inherit it.
_SIG = None
_ARCH = None
_CU = None


def mega_moe_tables() -> list:
    """The tuned table a MegaMoE instance's host code reads: the combine
    kernels are parameterized by the rows of the device."""
    from aiter.jit.core import AITER_CONFIGS

    return [AITER_CONFIGS.AITER_CONFIG_DISPATCH_COMBINE_INTRANODE_FILE]


# A GEMM picks kernels by M's tile counts, which is not monotonic in M: a
# launch that fits one workgroup runs another kernel than one of two
# (gfx1250), a remainder of the 256-row tiles that leaves CUs idle runs as a
# round of sub-tiles (the gfx950 4-wave GEMM: ``parents % cus``). Between
# two M that request the same kernels others may request another, so a
# replay of a GEMM (``Entry.tiles``) names every tile edge instead of
# bisecting to them: of the smallest tile (16 rows) up to ``_TILE_DENSE``
# rows, of the largest (256 rows) up to ``_TILE_FAR``, which is two rounds
# of the largest device's CUs (256) in tiles of 256 rows: every remainder
# such a plan can leave. Beyond, the remainders repeat.
_TILE = 16
_TILE_DENSE = 16384
_TILE_FAR = 2 * 256 * 256


def _tuned_tokens(tables, sizes=None) -> set:
    """The token counts the rows of ``tables`` are tuned at (their ``M`` or
    ``token`` column): where the runtime's lookups change rows. A GEMM
    table holds the rows of every model, tens of thousands of them: those
    of another N or K than a tensor of the call has (``sizes``: every
    dimension of its tensors; an MXFP4 operand holds two values a byte) are
    no row a lookup of this call finds."""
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
    from aiter.ops.flydsl.call_warm_up import TensorSpec

    return {
        size
        for _, spec in signature.args
        if isinstance(spec, TensorSpec)
        for size in spec.shape
        if size is not None
    }


def token_points(
    captured: int | None,
    bound: int | None = None,
    tables=(),
    tiles: bool = False,
    sizes=None,
) -> list:
    """The M a call entry is replayed at first (see the module doc):
    ``tables`` are its tuned tables (``sizes``: see :func:`_tuned_tokens`),
    and with ``tiles`` every tile edge is one."""
    bound = max_m() if bound is None else bound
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
    if tiles:
        edges += range(_TILE, min(bound, _TILE_DENSE) + 1, _TILE)
        edges += range(_TILE_DENSE, min(bound, _TILE_FAR) + 1, 256)
    for edge in edges:
        points.update((edge - 1, edge, edge + 1))
    if captured is not None:
        points.add(int(captured))
    top = max(bound, captured or 0)
    return sorted(p for p in points if 0 <= p <= top)


# Host queries that ask the C++ side which kernels the live device has (it
# reads the device, which a replay hides, and aborts without one):
# (module, function). A replay answers one both ways, and builds what the
# call requests under either answer: more than the device needs, never less.
_DEVICE_PROBES = (("aiter", "fmoe_fp8_blockscale_g1u1_has_kernel"),)


class _Probes:
    """The answer the probes give in this run of the call, and whether one
    was asked."""

    answer = 1
    asked = False


@contextlib.contextmanager
def _entry_context(entry_name: str):
    """What a replay of the entry needs besides the dry run: host queries of
    the live device stood in (MoE, GEMM), mori's shmem faked (MegaMoE)."""
    import importlib
    from unittest import mock

    if entry_name == "mega_moe_v2":
        import torch

        from aiter.aot.flydsl.mega_moe import _fake_shmem

        with _fake_shmem(torch.device("cuda", 0)):
            yield
        return
    from aiter.aot.flydsl.moe import _without_device_queries

    def probe(*_args, **_kwargs):
        _Probes.asked = True
        return _Probes.answer

    with contextlib.ExitStack() as stack:
        stack.enter_context(_without_device_queries())
        for module, name in _DEVICE_PROBES:
            stack.enter_context(
                mock.patch.object(importlib.import_module(module), name, probe)
            )
        yield


def _run(signature, m) -> None:
    """One call of the signature at M = ``m`` (an instance: constructed and
    loaded), under the dry run the caller entered."""
    import torch

    from aiter.ops.flydsl.call_warm_up import ENTRIES, remake_call, target_of

    entry = ENTRIES[signature.entry]
    target = target_of(signature.entry)
    kwargs = remake_call(signature, m)
    if entry.kind == "instance":
        instance = target(**kwargs)
        instance.preload_aot_bundles()
        # preload_aot_bundles() leaves out the input quant kernel, which
        # forward and quantize() launch.
        instance.quantize(
            torch.empty((2, instance.model_dim), dtype=torch.bfloat16, device="cuda")
        )
        return
    target(**kwargs)


# How a call ended at an M, besides running through.
_REFUSED = "refused"  # by the runtime, which raises at that M too
_OTHER_BACKEND = "other backend"  # launched there, where a dry run cannot follow
_FAILED = "failed"  # the dry run itself: the replay must not pass it over


def _verdict(error: BaseException) -> str:
    """What ``error``, raised by a call at an M, says of that M. The runtime
    refuses with a ValueError, a NotImplementedError, a RuntimeError or an
    assertion. An error on the way through another backend's code (Triton,
    the asm gate) is a launch of that backend's, which the runtime carries
    out. Reaching the GPU runtime, an op FakeTensors do not carry out (its
    result depends on data), or a TypeError, AttributeError or NameError
    (the host code tripping over a stand-in of the dry run) is none of the
    runtime's: a launch at such an M may go on to kernels the replay never
    saw, so the replay fails."""
    from torch._subclasses import fake_tensor

    from aiter.aot.flydsl.dry_run import GpuRuntimeReached
    from aiter.aot.flydsl.replay import _OTHER_BACKENDS, ReplayHookBroken

    if isinstance(error, (GpuRuntimeReached, ReplayHookBroken)):
        return _FAILED
    # The files the error passed, below the entry's wrapper.
    files = [frame.filename for frame in traceback.extract_tb(error.__traceback__)]
    files = [f for f in files if not f.endswith(("call_warm_up.py", "call_replay.py"))]
    # (The replays' own directory is no FlyDSL code: the stand-in of a
    # Triton launch raises from ``dry_run.py``.)
    flydsl, aot = f"{os.sep}flydsl{os.sep}", os.path.dirname(os.path.abspath(__file__))
    if any(m in f for f in files for m in _OTHER_BACKENDS) and not any(
        flydsl in f and not os.path.abspath(f).startswith(aot) for f in files
    ):
        return _OTHER_BACKEND
    fake = (
        getattr(fake_tensor, "UnsupportedFakeTensorException", ()),
        getattr(fake_tensor, "DynamicOutputShapeException", ()),
        getattr(fake_tensor, "DataDependentOutputException", ()),
    )
    if isinstance(error, (*fake, TypeError, AttributeError, NameError)):
        return _FAILED
    return _REFUSED


def _run_each_answer(signature, m) -> None:
    """:func:`_run`, and where it asked a device probe (``_DEVICE_PROBES``),
    again under the other answer. Raises what the call raised: under every
    answer, or under one where that is the dry run's own failure."""
    errors, runs = [], 0
    _Probes.asked = False
    for _Probes.answer in (1, 0):
        runs += 1
        try:
            _run(signature, m)
        except Exception as error:  # noqa: BLE001  judged below
            errors.append(error)
        if not _Probes.asked:
            break
    failed = [error for error in errors if _verdict(error) == _FAILED]
    if failed or len(errors) == runs:
        raise (failed or errors)[0]


def _replay_point(m=None, only=None, share=None) -> dict:
    """Replay the signature at ``m``: name its entries, or build the entries
    of ``only``, or the ``share`` (index, count) of them, and name the
    others."""
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.aot.flydsl.replay import requested_kernels
    from aiter.ops.flydsl.aot_cache import build_only, build_share, requested_entries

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
        with requested_kernels() as kernels, collect as entries:
            with (
                dry_run(_ARCH, _CU, name=device.get("name"), python_ops=True),
                _entry_context(signature.entry),
            ):
                _run_each_answer(signature, m)
    except Exception as error:  # noqa: BLE001  judged by its verdict
        verdict = _verdict(error)
        if verdict != _OTHER_BACKEND:
            result["error"] = f"{type(error).__name__}: {error}"
            result["fatal"] = verdict == _FAILED
            if os.environ.get("AITER_FLYDSL_AOT_TRACEBACK") == "1":
                traceback.print_exc()
    if "error" not in result:
        result["kernels"] = sorted(str(k) for k in kernels or ())
    # Also those requested before the runtime refused the call (a launch
    # before the refusal launches at that M too).
    result["entries"] = sorted(list(e) for e in (entries or ()))
    result["absent"] = sorted(list(e) for e in getattr(entries, "absent", ()))
    result["compile_time"] = time.time() - started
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
    return {"named": [_replay_point(m) for m in ms], "compile_time": 0.0}


def _name_points(points: list) -> dict:
    """Each of ``points`` named (:func:`_replay_point`), a batch of them a
    worker: naming an M is some milliseconds of host code, less than
    forking a worker for it. The M of a batch whose worker died (a crash of
    the host code, not a refusal) are named again one a worker, to tell
    which of them it died at."""
    workers = get_max_workers(-(-len(points) // _BATCH), "fork")
    batches = [points[i::workers] for i in range(min(workers, len(points)))]
    named, alone = {}, []
    jobs = [{"ms": batch} for batch in batches]
    for batch, result in zip(batches, run_jobs_parallel(_name_batch, jobs)):
        if result.get("compile_time") is None:
            alone += batch
        else:
            named.update(zip(batch, result["named"]))
    jobs = [{"m": m} for m in alone]
    for m, result in zip(alone, run_jobs_parallel(_replay_point, jobs)):
        if result.get("compile_time") is None:
            result = {"m": m, "error": "the worker died", "fatal": True}
        named[m] = result
    return named


# The token counts a bisection names between two M at most: it ends at each
# M where the kernels change, so it needs far fewer, unless some launch puts
# the exact M in what it requests.
_PAIR_POINTS = 1024


def _pairs(named: dict) -> list:
    """Each two neighbouring M that request different kernels, or of which
    the runtime refuses one (the kernels may change between the last M it
    serves and the first it refuses), with M between them."""
    # (A call without a token count is named once, under None.)
    told = sorted(m for m, r in named.items() if m is not None and not r.get("fatal"))
    return [
        (low, high)
        for low, high in zip(told, told[1:])
        if high - low >= 2 and _identity(named[low]) != _identity(named[high])
    ]


def _bisect_pair(low: int, high: int, name, named: dict) -> bool:
    """Name (``name(m)``, into ``named``) the M between ``low`` and ``high``
    at which the request changes: the middle of every two M that request
    different kernels (or of which the runtime refuses one), until they are
    neighbours. False where it stopped at ``_PAIR_POINTS`` token counts."""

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
    """:func:`_bisect_pair` of each of ``pairs``, in one worker: a bisection
    is some tens of token counts named one after the other."""
    named, capped = {}, False
    for low, high in pairs:
        capped |= not _bisect_pair(low, high, _replay_point, named)
    return {"named": list(named.items()), "capped": capped, "compile_time": 0.0}


def _bisect_points(named: dict) -> bool:
    """Name every M at which the request changes between two of ``named``
    (into it). False where a bisection was stopped."""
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
        named.update((m, r) for m, r in result["named"])
    return not capped


def _absent(named: dict) -> dict:
    """Each entry the named M request with no object on disk for them, and
    the first M that requests it so."""
    first = {}
    for m in sorted(named, key=lambda v: (v is None, v)):
        for entry in named[m].get("absent", ()):
            first.setdefault(tuple(entry), m)
    return first


# Workers that build an instance's kernels between them (``build_share``):
# an instance requests some tens of kernels, a few of them large.
_INSTANCE_SHARES = 32


def _build_instance() -> dict:
    """An instance entry, built without naming it first (making the instance
    is seconds of host code): workers that each make it and build their
    share of its kernels. Returns what the one point names; a share whose
    export fails, fails (``common``: its job has no result)."""
    shares = get_max_workers(_INSTANCE_SHARES, "fork")
    jobs = [{"share": [index, shares]} for index in range(shares)]
    named = {"m": None, "entries": set(), "kernels": [], "compile_time": 0.0}
    for result in run_jobs_parallel(_replay_point, jobs):
        if result.get("compile_time") is None:
            result = {"error": "a share's worker failed", "fatal": True}
        if "error" in result:
            named.update(error=result["error"], fatal=result.get("fatal", False))
        named["entries"].update(map(tuple, result.get("entries", ())))
    named["entries"] = sorted(named["entries"])
    return {None: named}


def replay(signature, arch: str, cu_num: int) -> int:
    """Replay ``signature`` for the device; returns the exit status."""
    global _SIG, _ARCH, _CU
    from aiter.ops.flydsl.call_warm_up import ENTRIES, resolve

    _SIG, _ARCH, _CU = signature, arch, cu_num
    entry = ENTRIES[signature.entry]
    started = time.time()
    print(f"[aiter] FlyDSL call replay {arch} cu_num={cu_num}: {signature.describe()}")
    if entry.prepare:
        resolve(entry.prepare)(arch, cu_num)
    # Frozen once for the worker pools of the whole replay: each pool would
    # collect this process's heap again before it forks (half a second).
    with _lean_fork_parent("fork"):
        ok = _replay(signature, entry, arch)
    print(
        f"[aiter] FlyDSL call replay {'done' if ok else 'FAILED'} in "
        f"{time.time() - started:.1f} s",
        flush=True,
    )
    return 0 if ok else 1


def _replay(signature, entry, arch: str) -> bool:
    from aiter.ops.flydsl.call_warm_up import _tables

    if entry.kind != "instance":
        points = token_points(
            signature.m,
            tables=_tables(entry),
            tiles=entry.tiles,
            sizes=_sizes(signature),
        )
        # The captured call first, in this process: its workers then
        # inherit the modules and tuned tables it loaded, which each would
        # load again (half a second a worker).
        first = _replay_point(signature.m)
        named = _name_points([m for m in points if m != signature.m])
        named[signature.m] = first
        absent = None
        capped = not _bisect_points(named)
    else:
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
        f"{len(covered)} entries, {len(absent)} to build",
        flush=True,
    )
    # Build each absent entry once, by a replay of an M that requests it;
    # then name again one M of each set of kernels the call requests (the
    # others of the set request the same entries), and the M that built: an
    # entry whose object is not there, or serves other constexpr values than
    # such an M passes, is absent still, and built by that M.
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
        again = {
            frozenset(tuple(e) for e in r.get("entries", ())): m
            for m, r in named.items()
        }
        again = sorted(
            {*again.values(), *absent.values()}, key=lambda m: (m is None, m)
        )
        named.update(_name_points(again))
        absent = _absent({m: named[m] for m in again})
        # A naming worker that died here told nothing of what is on disk.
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
    # A bisection that stopped left token counts unnamed: no warm-up.
    return not (fatal or errors or absent or capped)


def _end_with_process(parent: int) -> None:
    """End this process (its workers with it: theirs is the signal) when
    the process ``parent`` has ended, whichever of its threads started this
    one."""
    import ctypes
    import threading
    import time

    def watch():
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(1)

    threading.Thread(target=watch, daemon=True, name="replay-parent-watch").start()
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, 0, 0, 0, 0)  # PR_SET_PDEATHSIG off
    except (AttributeError, OSError):
        pass  # not Linux


def serve(fd: int, arch: str, cu_num: int) -> None:
    """Replay each signature a line of stdin names (``{"spec": its file,
    "log": where the replay's output goes}``) and answer its exit status on
    ``fd``: the replay server of a process (``call_warm_up._serve``), which
    imports aiter once for all its signatures. It ends with stdin, or after
    ``AITER_FLYDSL_AOT_WARM_UP_SERVER_IDLE`` seconds (default 60) without a
    signature. It ends with the process that started it, not with the
    thread of it that did (as ``PR_SET_PDEATHSIG`` has it: a pool thread
    that made a model's first call and ended would end a replay another
    thread waits for)."""
    import json
    import select

    from aiter.ops.flydsl.call_warm_up import SERVER_IDLE_ENV

    _end_with_process(os.getppid())

    try:
        idle = float(os.environ[SERVER_IDLE_ENV])
    except (KeyError, ValueError):
        idle = 60.0
    first = True
    with os.fdopen(fd, "w") as answers:
        while select.select([sys.stdin], [], [], idle)[0]:
            line = sys.stdin.readline()
            if not line:
                break
            request = json.loads(line)
            if not first:
                sys.stdout.flush()
                sys.stderr.flush()
                with open(request["log"], "w") as log:
                    os.dup2(log.fileno(), 1)
                    os.dup2(log.fileno(), 2)
            first = False
            try:
                with open(request["spec"], "rb") as f:
                    code = replay(pickle.load(f), arch, cu_num)
            except Exception:  # noqa: BLE001  this signature's failure
                traceback.print_exc()
                code = 1
            sys.stdout.flush()
            sys.stderr.flush()
            answers.write(f"{request.get('id', '-')} {code}\n")
            answers.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", help="the call signature file")
    parser.add_argument(
        "--serve",
        type=int,
        metavar="FD",
        help="replay the signatures named on stdin, one a line, and answer "
        "each exit status on this descriptor",
    )
    parser.add_argument("--arch", required=True)
    parser.add_argument("--cu-num", type=int, required=True)
    parser.add_argument("--entries-only", action="store_true")
    args = parser.parse_args()
    if args.entries_only:
        from aiter.ops.flydsl.aot_cache import ENTRIES_ONLY_ENV

        os.environ[ENTRIES_ONLY_ENV] = "1"
    check_replay_process(args.arch)
    if args.serve is not None:
        serve(args.serve, args.arch, args.cu_num)
        return
    with open(args.spec, "rb") as f:
        signature = pickle.load(f)
    sys.exit(replay(signature, args.arch, args.cu_num))


if __name__ == "__main__":
    main()
