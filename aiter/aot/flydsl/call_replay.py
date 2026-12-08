#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The replay of a call signature (``aiter.ops.flydsl.call_warm_up``).

The runtime's warm-up of an entry call runs::

    python -m aiter.aot.flydsl.call_replay --arch <gfx> --cu-num <cu> \\
        --entries-only --spec <signature file>

(through ``aot_warm_up_child.py``, with ``replay_env``: the GPUs hidden,
``AITER_AOT_REPLAY=1``). It calls the entry the signature names -- the same
function the caller called, not a copy of its logic -- inside
:func:`aiter.aot.flydsl.dry_run.dry_run`, on FakeTensors remade from the
signature, so the runtime's own host code looks its tables up and picks its
kernels.

A call entry (``fused_moe``, ...) is replayed at every token count M the
runtime may tell apart (:func:`token_points`): each M from 0 to 16, each
power of two up to the bound and its neighbours, the runtime's own
boundaries (the tiers of ``get_padded_M``, the activation-dtype bounds of
``policy.activation_dtype_bounds``) and the captured M. Where two
neighbouring M request different kernels, the M between them are bisected
until every M at which the request changes is found (each choice the
runtime makes from M is monotonic in M). The bound is
``AITER_FLYDSL_AOT_WARM_UP_MAX_M`` (default ``8 * 131072``): the last tier
of ``get_padded_M`` serves every M above it with the rows tuned at 131072,
so above it only M-dependent launch geometry changes, which the powers of
two up to eight times the tier and the bisection between them reach; no
deployment profile of aiter's tables passes more tokens a rank. An M the
runtime refuses (it raises) requests nothing and bounds no bisection.

An instance entry (``MegaMoEV2``) is constructed from the signature and
loads every kernel it may launch (``preload_aot_bundles``, ``quantize``).

Each M is first only named (``aot_cache.requested_entries``: host code, no
trace), in a pool of workers, with the entries that have no object on disk
for its arguments; then each such entry is built by one worker, which
replays the first M that lacks it and builds that entry alone
(``aot_cache.build_only``), and every M is named again (an object bakes the
constexpr values of the M that built it). The replay fails (and is not
stamped) where the captured call itself fails, or where an entry it named
has no object for some M at the end: an export that failed is not taken for
a warm-up. An M the runtime refuses still builds what it requested before
it raised. Bisection stops at ``_MAX_POINTS`` token counts (a warning).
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
    check_replay_process,
    run_jobs_parallel,
)

_DEFAULT_MAX_M = 8 * 131072
# The signature this process replays: forked workers inherit it.
_SIG = None
_ARCH = None
_CU = None


def mega_moe_tables() -> list:
    """The tuned table a MegaMoE instance's host code reads: the combine
    kernels are parameterized by the rows of the device."""
    from aiter.jit.core import AITER_CONFIGS

    return [AITER_CONFIGS.AITER_CONFIG_DISPATCH_COMBINE_INTRANODE_FILE]


def max_m() -> int:
    from aiter.ops.flydsl.call_warm_up import MAX_M_ENV

    try:
        return max(1, int(os.environ[MAX_M_ENV]))
    except (KeyError, ValueError):
        return _DEFAULT_MAX_M


def token_points(captured: int | None, bound: int | None = None) -> list:
    """The M a call entry is replayed at first (see the module doc)."""
    bound = max_m() if bound is None else bound
    points = set(range(17))
    power = 16
    while power <= bound:
        points.update((power - 1, power, power + 1))
        power *= 2
    edges = []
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
    for edge in edges:
        points.update((edge - 1, edge, edge + 1))
    if captured is not None:
        points.add(int(captured))
    top = max(bound, captured or 0)
    return sorted(p for p in points if 0 <= p <= top)


@contextlib.contextmanager
def _entry_context(entry_name: str):
    """What a replay of the entry needs besides the dry run: host queries of
    the live device stood in (MoE), mori's shmem faked (MegaMoE)."""
    if entry_name == "mega_moe_v2":
        import torch

        from aiter.aot.flydsl.mega_moe import _fake_shmem

        with _fake_shmem(torch.device("cuda", 0)):
            yield
    else:
        from aiter.aot.flydsl.moe import _without_device_queries

        with _without_device_queries():
            yield


def _run(signature, m) -> None:
    """One call of the signature at M = ``m`` (an instance: constructed and
    loaded), under the dry run the caller entered."""
    import torch

    from aiter.ops.flydsl.call_warm_up import ENTRIES, remake_call, resolve

    entry = ENTRIES[signature.entry]
    target = resolve(entry.target)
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


def _replay_point(m=None, only=None) -> dict:
    """Replay the signature at ``m``: name its entries (``only`` None), or
    build the entries of ``only`` and name the others."""
    from aiter.aot.flydsl.dry_run import GpuRuntimeReached, dry_run
    from aiter.aot.flydsl.replay import ReplayHookBroken, requested_kernels
    from aiter.ops.flydsl.aot_cache import build_only, requested_entries

    signature = _SIG
    device = dict(signature.device)
    result = {"m": m, "compile_time": None}
    started = time.time()
    naming = only is None
    collect = (
        requested_entries()
        if naming
        else build_only({tuple(item) for item in only})
    )
    entries = None
    try:
        with requested_kernels() as kernels, collect as entries:
            with (
                dry_run(_ARCH, _CU, name=device.get("name"), python_ops=True),
                _entry_context(signature.entry),
            ):
                _run(signature, m)
        result["kernels"] = sorted(str(k) for k in kernels)
    except (GpuRuntimeReached, ReplayHookBroken) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["fatal"] = True
    except Exception as error:  # noqa: BLE001  judged by the caller
        result["error"] = f"{type(error).__name__}: {error}"
        if os.environ.get("AITER_FLYDSL_AOT_TRACEBACK") == "1":
            traceback.print_exc()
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


def _name_points(points: list) -> dict:
    jobs = [{"m": m} for m in points]
    results = run_jobs_parallel(_replay_point, jobs)
    named = {}
    for m, result in zip(points, results):
        if result.get("compile_time") is None:
            # The worker died (a crash of the host code, not a refusal).
            result = {"m": m, "error": "the worker died", "fatal": True}
        named[m] = result
    return named


# The token counts one replay names at most: bisection ends at each M where
# the kernels change, so a call needs far fewer, unless some launch puts the
# exact M in what it requests.
_MAX_POINTS = 4096


def _between(named: dict) -> list:
    """The M to replay next: the middle of each two neighbouring served M
    that request different kernels."""
    served = sorted(m for m, r in named.items() if _identity(r) is not None)
    middles = []
    for low, high in zip(served, served[1:]):
        if high - low >= 2 and _identity(named[low]) != _identity(named[high]):
            middles.append((low + high) // 2)
    return middles


def _absent(named: dict) -> dict:
    """Each entry the named M request with no object on disk for them, and
    the first M that requests it so."""
    first = {}
    for m in sorted(named, key=lambda v: (v is None, v)):
        for entry in named[m].get("absent", ()):
            first.setdefault(tuple(entry), m)
    return first


def replay(signature, arch: str, cu_num: int) -> int:
    """Replay ``signature`` for the device; returns the exit status."""
    global _SIG, _ARCH, _CU
    from aiter.ops.flydsl.call_warm_up import ENTRIES

    _SIG, _ARCH, _CU = signature, arch, cu_num
    entry = ENTRIES[signature.entry]
    started = time.time()
    print(f"[aiter] FlyDSL call replay {arch} cu_num={cu_num}: {signature.describe()}")
    if entry.kind != "instance":
        # The C++ module of a host-side query the MoE host code calls for
        # real, built once here rather than in every worker.
        from aiter.aot.flydsl.moe import _load_host_helpers

        _load_host_helpers(arch, cu_num)
        points = token_points(signature.m)
    else:
        points = [None]
    named = _name_points(points)
    rounds, capped = 0, False
    while True:
        middles = [m for m in _between(named) if m not in named]
        if not middles:
            break
        if len(named) + len(middles) > _MAX_POINTS:
            capped = True
            break
        rounds += 1
        named.update(_name_points(middles))
    fatal = [r for r in named.values() if r.get("fatal")]
    captured = named.get(signature.m if entry.kind != "instance" else None)
    if captured is not None and "error" in captured and not captured.get("fatal"):
        fatal.append(captured)
    refused = Counter(
        r["error"] for r in named.values() if "error" in r and not r.get("fatal")
    )
    covered = {tuple(e) for r in named.values() for e in r.get("entries", ())}
    absent = _absent(named)
    print(
        f"[aiter] FlyDSL call replay: {len(named)} token counts "
        f"({rounds} bisection rounds), {len(covered)} entries, "
        f"{len(absent)} to build",
        flush=True,
    )
    # Build each absent entry once, by a replay of an M that requests it;
    # then name every M again: an entry whose object serves other constexpr
    # values at another M is absent there still, and built by that M.
    errors = []
    for _ in range(3):
        if not absent:
            break
        builds = [{"m": m, "only": [list(e)]} for e, m in sorted(absent.items(), key=repr)]
        for job, result in zip(builds, run_jobs_parallel(_replay_point, builds)):
            if result.get("compile_time") is None:
                errors.append((job, "the worker died"))
        named = _name_points(list(named))
        absent = _absent(named)
    for reason, count in refused.most_common(10):
        print(f"  [REFUSED] {count} token count(s): {reason}", flush=True)
    if capped:
        print(
            f"  [WARNING] bisection stopped at {_MAX_POINTS} token counts",
            flush=True,
        )
    for result in fatal:
        print(f"  [FAIL] M={result.get('m')}: {result.get('error')}", flush=True)
    for job, error in errors[:10]:
        print(f"  [FAIL] build of {job['only'][0]} at M={job['m']}: {error}", flush=True)
    for (name, digest), m in list(absent.items())[:10]:
        print(f"  [MISSING] {name}/{digest} (M={m}): not on disk after the replay", flush=True)
    ok = not (fatal or errors or absent)
    print(
        f"[aiter] FlyDSL call replay {'done' if ok else 'FAILED'} in "
        f"{time.time() - started:.1f} s",
        flush=True,
    )
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="the call signature file")
    parser.add_argument("--arch", required=True)
    parser.add_argument("--cu-num", type=int, required=True)
    parser.add_argument("--entries-only", action="store_true")
    args = parser.parse_args()
    if args.entries_only:
        from aiter.ops.flydsl.aot_cache import ENTRIES_ONLY_ENV

        os.environ[ENTRIES_ONLY_ENV] = "1"
    check_replay_process(args.arch)
    with open(args.spec, "rb") as f:
        signature = pickle.load(f)
    sys.exit(replay(signature, args.arch, args.cu_num))


if __name__ == "__main__":
    main()
