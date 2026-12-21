# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm a FlyDSL op up by replaying the call its caller really makes.

Entries are declared with :func:`replayed_entry` / :func:`replayed_instance`;
MoE replays on entry, other ops on the first miss. A replay uses the call's
signature (``call_replay.py``) and waits for it. See "Warming a call up" in
``docs/flydsl_aot_cache.md``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import importlib
import importlib.util
import inspect
import json
import logging
import os
import threading
import time
from collections import Counter
from pathlib import Path

try:  # dynamo folds it as is_compiling(), without its torch.jit check
    from torch.compiler import is_dynamo_compiling as _compiling
except ImportError:  # an older torch
    from torch.compiler import is_compiling as _compiling

from .call_signature import (
    ALIGN,
    TENSOR_ATTRS,
    CallSignature,
    Unreplayable,
    bind,
    capture,
    replayable,
    resolve,
)

logger = logging.getLogger("aiter")

STRICT_ENV = "AITER_FLYDSL_AOT_STRICT"
REPLAY_MODULE = "aiter.aot.flydsl.call_replay"
# 0 turns the warm-up of entry calls off, leaving the module warm-ups on.
SWITCH = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"


@functools.cache
def _default_max_m() -> int:
    # Eight times the last padded-M tier: above it only launch geometry
    # changes, which the powers of two up to here reach.
    from aiter.moev2.shapes import _PADDED_M_TIERS

    return 8 * max(_PADDED_M_TIERS)


def strict() -> bool:
    return os.environ.get(STRICT_ENV, "").strip() == "1"


def max_m() -> int:
    """The largest token count a call is replayed at."""
    try:
        return max(1, int(os.environ["AITER_FLYDSL_AOT_WARM_UP_MAX_M"]))
    except (KeyError, ValueError):
        return _default_max_m()


# --- Entries ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Entry:
    """A replayed entry, as its decorator declares it. Parameters: ``tokens``
    (dim 0 is M, the first gives it; ``flat``: M in all dims but the last),
    ``maybe_tokens`` (M rows if they have a token dim), ``pads`` (param,
    rows M is padded to), ``normalize`` (param, value held fixed),
    ``scaled`` (param, index of a tuple item that is a multiple of M),
    ``stand_ins`` (param, ``module:fn`` for a caller's hook),
    ``opaque_when_set`` (set: the call is unreplayable). ``tiles``: replay
    every tile edge. ``warm_on_entry``: settle before dispatch, even if every
    launch hits memory, on the current device's arch in ``entry_archs``
    (empty: all; elsewhere the first miss settles, as without it).
    ``edges``: optional replay point hook. ``archs``: archs with a replay
    (empty: all);
    ``prepare``/``context``/``load``/``probes``: ``module:fn`` hooks (see
    ``call_replay``; ``probes`` runs in the waiting process)."""

    name: str
    module: str
    qualname: str
    kind: str = "call"
    tokens: tuple = ()
    flat: tuple = ()
    maybe_tokens: tuple = ()
    pads: tuple = ()
    normalize: tuple = ()
    scaled: tuple = ()
    stand_ins: tuple = ()
    opaque_when_set: tuple = ()
    warm_on_entry: bool = False
    entry_archs: tuple = ()
    edges: str | None = None
    tiles: bool = False
    archs: tuple = ()
    prepare: str | None = None
    context: str | None = None
    load: str | None = None
    probes: str | None = None

    def parameters(self) -> tuple:
        return (
            *self.tokens,
            *self.flat,
            *self.maybe_tokens,
            *(k for k, _ in self.pads),
            *(k for k, _ in self.normalize),
            *(k for k, _ in self.scaled),
            *(k for k, _ in self.stand_ins),
            *self.opaque_when_set,
        )


ENTRIES: dict = {}  # name -> Entry
_wrapped: dict = {}  # name -> the function (or class) the replay calls


def ordinary_stage2(*, ordinary_stage2, stage2_args, stage2_kwargs):
    """Passed by a replay for a caller's ``_stage2_override``: launches the
    stage 2 the runtime picked (what fused_moe_run_stage2 runs by default;
    see the declaration of fused_moe_impl)."""
    return ordinary_stage2(*stage2_args, **stage2_kwargs)


ORDINARY_STAGE2 = f"{__name__}:ordinary_stage2"
HOST_CONTEXT = "aiter.aot.flydsl.call_replay:host_context"
MOE_REPLAY = {
    "warm_on_entry": True,
    # Where the grouped/tuned MoE paths pick kernels by M inside a hit. On
    # other archs (gfx942: CK/ASM MoE) the first miss settles, as before.
    "entry_archs": ("gfx950", "gfx1250"),
    "edges": "aiter.aot.flydsl.moe:call_edges",
    "prepare": "aiter.aot.flydsl.moe:_prepare_call",
    "context": HOST_CONTEXT,
    "probes": "aiter.aot.flydsl.call_replay:moe_probe_answers",
}
# A GEMM entry: its kernels follow M's tile counts.
GEMM_REPLAY = {"tiles": True, "context": HOST_CONTEXT}


def _declare(name: str, fn, kind: str, declared: dict) -> Entry:
    entry = Entry(name, fn.__module__, fn.__qualname__, kind=kind, **declared)
    if kind == "instance":
        entry = dataclasses.replace(entry, qualname=fn.__qualname__.rpartition(".")[0])
    parameters = inspect.signature(fn).parameters
    unknown = [p for p in entry.parameters() if p not in parameters]
    if unknown:
        raise TypeError(f"the entry {name!r} declares unknown {', '.join(unknown)}")
    if kind == "call" and not entry.tokens:
        raise TypeError(f"the entry {name!r} declares no token parameter")
    if any(p not in entry.tokens for p, _ in entry.pads):
        raise TypeError(f"the entry {name!r} pads a non-token parameter")
    known = ENTRIES.get(name)
    if known is not None and (known.module, known.qualname) != (
        entry.module,
        entry.qualname,
    ):
        raise ValueError(f"the entry name {name!r} is taken")
    ENTRIES[name] = entry
    _on_entry_by.pop(name, None)
    return entry


# --- Frames: the entry call a thread is inside of ---------------------------


class _Local(threading.local):
    # call: innermost frame [outer frame, (Entry, Signature) or None for an
    # instance's constructor or method, args, kwargs, warm-up state: None
    # until settled, or the instance's _Pending].
    call = None
    busy = False  # settling a frame, or inside not_a_launch()


_local = _Local()
_NOT_WARMED_UP = object()  # off, skipped, under torch.compile, ...
_FAILED = object()  # its replay failed


class _Pending:
    """An instance entry's signature, captured by its constructor and warmed
    up at the first launch inside the instance that misses. Shared by every
    frame of the instance; what it came to is read from ``_settled``, so a
    warm-up that did not settle (COMPILE_ONLY, an error) is tried again."""

    __slots__ = ("entry", "signature")

    def __init__(self, entry, signature):
        self.entry, self.signature = entry, signature


def _state(frame):
    """A frame's warm-up state: None while unsettled, the settled
    signature, ``_FAILED`` or ``_NOT_WARMED_UP``."""
    state = frame[4]
    if type(state) is _Pending:
        known = _settled.get(state.signature.digest())
        return None if known is None else _as_state(known)
    return state


def _as_state(settled: tuple):
    """A frame's state of (outcome, signature) from ``_settled``."""
    from . import aot_warm_up

    outcome, signature = settled
    if outcome == aot_warm_up.FAILED:
        return _FAILED
    if outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        return signature
    return _NOT_WARMED_UP


class StrictCompileError(AssertionError):
    """A FlyDSL kernel was built at a launch inside a warmed-up entry call
    (``AITER_FLYDSL_AOT_STRICT=1``)."""


def warm_up_launch(settle: bool = True):
    """Called where a launch is about to build a kernel: warm up the entry
    call this thread is inside of (outermost first, instance methods last)
    and return its settled signature, ``_FAILED``, or None. ``settle=False``
    only reads what the calls came to. Nothing raises."""
    frame = _local.call
    if frame is None:
        return None
    if frame[0] is None:
        frames = (frame,)
    else:
        calls, methods = [], []
        while frame is not None:
            (methods if frame[1] is None else calls).append(frame)
            frame = frame[0]
        frames = (*reversed(calls), *methods)
    for frame in frames:
        state = _state(frame)
        if state is None:
            if not settle or _local.busy:
                continue
            pending = frame[4]
            entry = pending.entry if pending is not None else frame[1][0]
            _local.busy = True
            try:
                if _on_entry(entry):
                    import torch

                    if (
                        torch.cuda.is_initialized()
                        and torch.cuda.is_current_stream_capturing()
                    ):
                        return None
                if pending is None:
                    state = _settle_call(*frame[1:4])
                else:
                    state = _settle_signature(pending.signature)
            except Exception as error:  # noqa: BLE001  the launch goes on without it
                logger.warning(
                    f"FlyDSL AOT warm-up of a {entry.name} call failed: "
                    f"{type(error).__name__}: {error}"
                )
                state = _NOT_WARMED_UP
            finally:
                _local.busy = False
            if pending is None:
                frame[4] = state
        if state is not _NOT_WARMED_UP:
            return state
    return None


def nested_frame_needed() -> bool:
    """Whether an entry called from code that may run inside another entry
    should push its own frame: not when this process does not warm up, nor
    inside an entry call, whose warm-up (outermost first) replays what the
    nested call launches."""
    return _ACTIVE is not False and _local.call is None


@contextlib.contextmanager
def not_a_launch():
    """Around a trace that builds nothing a launch waits for: no warm-up,
    no strict check."""
    before = _local.busy
    _local.busy = True
    try:
        yield
    finally:
        _local.busy = before


_logged: set = set()  # (kind, key) logged once


def _first(kind: str, key) -> bool:
    """Whether (kind, key) is logged for the first time."""
    if (kind, key) in _logged:
        return False
    _logged.add((kind, key))
    return True


def try_preload(what: str, fn, *args) -> bool:
    """Run an optional, local (no collective) preload of ``what``. A failure
    is logged once and leaves its launchers to compile at first use, as
    without the preload; under strict it raises."""
    try:
        fn(*args)
    except Exception:
        if strict():
            raise
        if _first("preload", what):
            logger.warning(
                f"FlyDSL preload of {what} failed; its kernels compile at " "first use",
                exc_info=True,
            )
        return False
    return True


def check_launch(kernel: str, kind: str) -> None:
    """Called inside an entry call where a launch misses the AOT cache
    (``kind`` "miss"), or FlyDSL traces ("trace", which settles the
    warm-up first) or compiles ("compile") a kernel: raises under strict
    mode after the call's warm-up (or its failure), else logs the kernel
    once."""
    if _local.busy:
        return
    signature = warm_up_launch(settle=kind == "trace")
    if signature is None:
        return
    if strict():
        warmed = (
            "inside an entry call whose warm-up failed (see its warning)"
            if signature is _FAILED
            else f"after the warm-up of {signature.describe()}"
        )
        raise StrictCompileError(f"FlyDSL {kind} of {kernel} at a launch {warmed}")
    if signature is _FAILED or not _first("launch", kernel):
        return
    why = (
        "cannot spare a process the trace of a kernel outside the AOT cache"
        if kind == "trace"
        else "did not build it"
    )
    logger.warning(
        f"FlyDSL {kind} of {kernel} at a launch: the warm-up of "
        f"{signature.describe()} {why}. Later ones of it are not logged; "
        f"{STRICT_ENV}=1 raises instead."
    )


# --- Watching FlyDSL's own trace and compile --------------------------------
# A kernel outside every AOT cache is traced/compiled by FlyDSL at a launch.
# FlyDSL has no hook for it, so these two functions are wrapped (pass-through
# ``*args, **kwargs``), once per process that warms up.

_WATCHED = (
    ("flydsl.compiler.jit_function", "JitFunction", "_trace", "trace"),
    ("flydsl.compiler.jit_function", "MlirCompiler", "compile", "compile"),
)
_watch_lock = threading.Lock()
_watch_state = None  # None | "on" | the problem


def _kernel_name(kind: str, args: tuple, kwargs: dict) -> str:
    name = kwargs.get("func_name")
    if name is None and args:
        name = getattr(getattr(args[0], "func", None), "__qualname__", None)
    return str(name) if name is not None else f"({kind})"


def _watcher(original, kind: str):
    from flydsl.utils import env as fly_env

    # Only the trace settles a warm-up: the compile runs under FlyDSL's
    # artifact lock, the trace (FlyDSL 0.5.x) under no file lock.
    @functools.wraps(original)
    def watched(*args, **kwargs):
        if _local.call is not None and not fly_env.compile.compile_only:
            check_launch(_kernel_name(kind, args, kwargs), kind)
        return original(*args, **kwargs)

    return watched


def watch_flydsl() -> str | None:
    """Wrap FlyDSL's trace and compile, once per process. Returns None, or
    what is wrong with this FlyDSL (logged once)."""
    global _watch_state
    with _watch_lock:
        if _watch_state is not None:
            return None if _watch_state == "on" else _watch_state
        try:
            wrappers = []
            for module_name, cls_name, attr, kind in _WATCHED:
                owner = getattr(importlib.import_module(module_name), cls_name)
                raw = inspect.getattr_static(owner, attr)
                if not callable(getattr(owner, attr)):
                    raise TypeError(f"{cls_name}.{attr} is not callable")
                if isinstance(raw, (classmethod, staticmethod)):
                    wrapper = type(raw)(_watcher(raw.__func__, kind))
                else:
                    wrapper = _watcher(raw, kind)
                wrappers.append((owner, attr, wrapper))
        except Exception as error:  # noqa: BLE001  another FlyDSL, or none
            _watch_state = (
                f"this FlyDSL cannot be watched ({type(error).__name__}: "
                f"{error}): a kernel outside the AOT cache is not warmed up, "
                f"and strict mode does not see it"
            )
            quiet = importlib.util.find_spec("flydsl") is None
            logger.log(logging.DEBUG if quiet else logging.WARNING, _watch_state)
            return _watch_state
        for owner, attr, wrapper in wrappers:
            setattr(owner, attr, wrapper)
        _watch_state = "on"
        return None


# --- The warm-up of signatures ----------------------------------------------

# digest -> (outcome, signature), settled once per process.
_settled: dict = {}


def _enabled() -> bool:
    from . import aot_warm_up

    return aot_warm_up.enabled() and os.environ.get(SWITCH, "").strip() != "0"


def _stamp_of(signature: CallSignature) -> Path:
    """Base name of the stamps, lock, signature file and log of a replay."""
    from .aot_cache import cache_root, fingerprint

    name = f"call-{signature.entry}-{signature.digest()}.done"
    return cache_root() / fingerprint() / "warm_up" / name


def _pending(signature: CallSignature):
    """The outcome without a replay, or (stamp, arch, cu) of the replay to
    run."""
    from aiter.jit.utils.build_targets import base_gfx_arch

    from . import aot_warm_up

    entry = ENTRIES[signature.entry]
    what = f"{signature.entry} {signature.digest()}"
    device = aot_warm_up._replay_device(what)
    if not isinstance(device, tuple):
        return device
    arch, cu = device
    called = dict(signature.device)
    if called and (
        base_gfx_arch(str(called.get("arch"))) != base_gfx_arch(arch)
        or called.get("cu_num") != cu
    ):
        # The call's tensors are on another device than the current one,
        # whose arch and CU count the AOT cache files entries under.
        return aot_warm_up._skipped(
            what,
            f"the call is on a {called.get('arch')} with {called.get('cu_num')} "
            f"CUs, the current device a {arch} with {cu}",
            logging.INFO,
        )
    if entry.archs and base_gfx_arch(arch) not in entry.archs:
        return aot_warm_up.NO_JOB
    opaque = [name for name, spec in signature.args if not replayable(spec)]
    if opaque:
        if _first("unreplayable", signature.entry):
            logger.info(
                f"FlyDSL AOT warm-up of a {signature.entry} call skipped: "
                f"{', '.join(opaque)} cannot be remade by a replay"
            )
        return aot_warm_up.SKIPPED
    stamp = _stamp_of(signature)
    stamped = aot_warm_up._stamped(stamp)
    if stamped:
        return stamped
    if not aot_warm_up._writable(stamp):
        return aot_warm_up._read_only_skipped(what, stamp)
    return stamp, arch, cu


def warm_up_signature(signature: CallSignature) -> tuple | None:
    """Warm ``signature`` up for the current GPU, once per process: replayed
    unless it has a valid stamp. Returns (``aot_warm_up`` outcome, the
    signature whose warm-up made the call), or None under ``COMPILE_ONLY``.
    Nothing raises."""
    from . import aot_warm_up

    return aot_warm_up.settle_once(
        _settled, signature.digest(), lambda: _warm_up(signature)
    )


def _warm_up(signature: CallSignature) -> tuple | None:
    from . import aot_warm_up

    def warm_up():
        pending = _pending(signature)
        if type(pending) is not tuple:
            return pending
        if not _may_replay(signature):
            return aot_warm_up.SKIPPED
        return _replay(signature, *pending)

    outcome = aot_warm_up.guarded(signature.describe(), warm_up)
    return None if outcome is None else (outcome, signature)


def _replay(signature: CallSignature, stamp: Path, arch: str, cu: int) -> str:
    """Run the replay unless another process runs it; then wait for that.
    One deadline, ``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` from now, bounds the
    waits for the lock and for a replay slot; the replay has a timeout of
    its own.

    The lock file is removed, still held, once the signature is stamped: a
    process waiting on it then finds the stamp, and one that comes later
    finds the stamp before it would take a lock."""
    from . import aot_warm_up

    since = time.time()
    deadline = since + aot_warm_up._timeout()
    while True:
        with aot_warm_up.stamp_lock(stamp, wait=False) as mine:
            if mine:
                outcome = aot_warm_up._stamped(stamp, since=since)
                if not outcome:
                    outcome = _replay_process(signature, stamp, arch, cu, deadline)
                if outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
                    stamp.with_suffix(".lock").unlink(missing_ok=True)
                return outcome
        with aot_warm_up.stamp_lock(
            stamp, wait=True, since=since, deadline=deadline
        ) as locked:
            stamped = aot_warm_up._stamped(stamp, since=since)
            if stamped:
                return stamped
            if not locked and time.time() >= deadline:
                return aot_warm_up._skipped(
                    f"{signature.entry} {signature.digest()}",
                    f"another process held the lock of {stamp.name} too long",
                )
            if not locked:
                time.sleep(0.2)  # ended without a stamp this process can take


def _replay_process(
    signature: CallSignature, stamp: Path, arch: str, cu: int, deadline: float
):
    """Replay ``signature`` in a process of its own (its lock held), and
    stamp what the process answered. ``SKIPPED``, with nothing stamped, if
    no replay slot came free before ``deadline``."""
    from . import aot_warm_up

    what = f"{signature.entry} {signature.digest()}"
    data = signature.to_json()
    probes = getattr(ENTRIES.get(signature.entry), "probes", None)
    if probes:
        try:
            data["probes"] = resolve(probes)(signature)
        except Exception as error:  # noqa: BLE001  the replay could not answer
            return aot_warm_up._skipped(
                what,
                f"the device probes of the call could not be answered: "
                f"{type(error).__name__}: {error}",
            )
    tag = f"{os.getpid()}.{threading.get_ident()}"
    spec = stamp.with_suffix(".call")
    tmp = spec.with_suffix(f".tmp{tag}")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    os.replace(tmp, spec)
    logger.info(f"FlyDSL AOT warm-up of {signature.describe()}")
    results = stamp.with_suffix(f".results{tag}")
    results.unlink(missing_ok=True)
    try:
        with aot_warm_up.replay_slot(stamp.parent, deadline) as slot:
            if not slot:
                return aot_warm_up._skipped(
                    what, f"no replay slot of {stamp.parent} came free in time"
                )
            code, took, command, log = aot_warm_up.run_replay(
                REPLAY_MODULE,
                arch,
                cu,
                stamp.with_suffix(".log"),
                ("--results", str(results), "--spec", str(spec)),
                workers=aot_warm_up._workers(),
            )
        try:
            answer = json.loads(results.read_text())
        except (OSError, ValueError):
            answer = {}
        if not isinstance(answer, dict):
            answer = {}
    finally:
        # The replay process read the signature file; nothing reads it later.
        results.unlink(missing_ok=True)
        spec.unlink(missing_ok=True)
    deps = answer.get("deps")
    if deps is None:  # not answered (a crash, a timeout)
        deps = aot_warm_up.replay_deps(aot_warm_up.imported_sources(), {})
    deps = aot_warm_up.with_parent_env(deps)
    outcome = aot_warm_up.stamp_replay(
        stamp,
        f"{REPLAY_MODULE} {signature.entry} {signature.digest()} for {arch} cu_num={cu}",
        answer.get("code", code if code != 0 else "no answer"),
        answer.get("seconds", took),
        command,
        log,
        deps=deps,
    )
    if outcome == aot_warm_up.WARMED_UP:
        log.unlink(missing_ok=True)  # a failure's log is kept, for its warning
    return outcome


@functools.cache
def _device_info_cached(index: int) -> tuple:
    import torch

    props = torch.cuda.get_device_properties(index)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    return (
        ("arch", arch),
        ("cu_num", int(props.multi_processor_count)),
        ("name", str(props.name)),
    )


def _call_device(entry: Entry, bound: dict) -> int | None:
    """The device index of the call's first token tensor on a GPU; None for
    the current device."""
    import torch

    for arg in entry.tokens:
        value = bound.get(arg)
        if isinstance(value, torch.Tensor) and value.device.type == "cuda":
            return value.device.index
    return None


def _device_info(index: int | None = None) -> tuple:
    """arch, CU count and name of the device ``index`` (default: the current
    one); the tuned combine table is keyed on the name."""
    try:
        import torch

        if torch.cuda.is_available():
            if index is None:
                index = torch.cuda.current_device()
            return _device_info_cached(index)
    except Exception:  # no device: the warm-up is skipped
        logger.debug("FlyDSL call warm-up: no device info", exc_info=True)
    return ()


# --- An entry call -----------------------------------------------------------

# None before the first entry call; True when this process warms up (wrappers
# note their calls); False otherwise (calls pass through).
_ACTIVE = None
_active_lock = threading.Lock()


def _unlock_in_child() -> None:
    """A fork copies held locks without the thread that would release them."""
    global _active_lock, _watch_lock
    _active_lock, _watch_lock = threading.Lock(), threading.Lock()


os.register_at_fork(after_in_child=_unlock_in_child)


def _activate() -> bool:
    """At the first entry call, once per process (the wrappers read no
    variable per call): whether this process warms entry calls up. If so,
    FlyDSL's trace and compile are watched from here on."""
    global _ACTIVE

    with _active_lock:
        if _ACTIVE is None:
            # No FlyDSL (optional on some installs): no kernel to warm up.
            _ACTIVE = _enabled() and importlib.util.find_spec("flydsl") is not None
            if _ACTIVE:
                problem = watch_flydsl()
                if problem and strict():
                    _ACTIVE = None  # the next call raises as well
                    raise RuntimeError(f"{STRICT_ENV}=1: {problem}")
        return bool(_ACTIVE)


# Replays of one entry's signatures a process starts at most (those found
# stamped do not count): far more means a parameter follows M without being
# declared a token one. MAX_REPLAYS_ENV overrides it, read at each replay; 0
# (or less) lifts it, for a sweep whose calls differ in more than M.
MAX_REPLAYS_ENV = "AITER_FLYDSL_AOT_MAX_REPLAYS"
_MAX_REPLAYS = 64
_replays_started: Counter = Counter()


def _max_replays() -> int:
    raw = os.environ.get(MAX_REPLAYS_ENV, "").strip()
    try:
        return int(raw) if raw else _MAX_REPLAYS
    except ValueError:
        return _MAX_REPLAYS


def _may_replay(signature: CallSignature) -> bool:
    name = signature.entry
    cap = _max_replays()
    if cap <= 0 or _replays_started[name] < cap:
        _replays_started[name] += 1
        return True
    if _first("capped", name):
        logger.warning(
            f"FlyDSL AOT warm-up: {cap} replays of {name} calls; "
            f"further ones are not warmed up. A parameter may follow the "
            f"token count undeclared ({MAX_REPLAYS_ENV}=0 lifts the cap): "
            f"{signature.describe()}"
        )
    return False


def _capture(site: tuple, args: tuple, kwargs: dict, keep: bool = False):
    """The signature of the entry call, or ``_NOT_WARMED_UP``. (The wrappers
    push no frame under torch.compile.) ``keep``: None instead where that is
    not a function of the arguments (the warm-up off, an error other than
    Unreplayable)."""
    entry, parameters = site
    if not _enabled():
        return None if keep else _NOT_WARMED_UP
    try:
        bound = bind(parameters, args, kwargs)
        device = _device_info(_call_device(entry, bound))
        return capture(entry.name, entry, bound, device, max_m())
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.debug(
            f"FlyDSL AOT warm-up: no signature of a {entry.name} call: {error}"
        )
        if keep and not isinstance(error, Unreplayable):
            return None
        return _NOT_WARMED_UP


def _settle_call(site: tuple, args: tuple, kwargs: dict):
    """The settled signature of the entry call, ``_FAILED`` or
    ``_NOT_WARMED_UP``."""
    signature = _capture(site, args, kwargs)
    if signature is _NOT_WARMED_UP:
        return signature
    return _settle_signature(signature)


def _settle_signature(signature: CallSignature):
    """``signature`` warmed up: its settled signature, ``_FAILED``,
    ``_NOT_WARMED_UP``, or None if not settled."""
    settled = warm_up_signature(signature)
    return None if settled is None else _as_state(settled)


def _eager_device():
    """Do not start replays from a CPU-only dispatch or device simulation."""
    import torch

    return torch.cuda.is_initialized() or torch.cuda.is_available()


# Entry name -> whether its calls settle on entry in this process: resolved
# once, at the first eager call (an entry's process serves one arch).
_on_entry_by: dict = {}


def _on_entry(entry: Entry) -> bool:
    """Whether ``entry`` settles at its call (warm_on_entry on this arch),
    rather than at its first miss."""
    on = _on_entry_by.get(entry.name)
    if on is None:
        on = entry.warm_on_entry
        if on and entry.entry_archs:
            from aiter.jit.utils.build_targets import base_gfx_arch

            arch = dict(_device_info()).get("arch")
            on = bool(arch) and base_gfx_arch(str(arch)) in entry.entry_archs
        _on_entry_by[entry.name] = on
    return on


def _framed(fn, site, signature, args, kwargs):
    """Run ``fn`` with a frame of this thread pushed."""
    local = _local
    outer = local.call
    local.call = [outer, site, args, kwargs, signature]
    try:
        if (
            outer is None
            and signature.entry.warm_on_entry
            and _state(local.call) is None
            and _eager_device()
            and _on_entry(signature.entry)
        ):
            warm_up_launch()
        return fn(*args, **kwargs)
    finally:
        local.call = outer


# --- The signature of a warm_on_entry call, per call ------------------------
# An entry that settles on entry needs its call's signature at every eager
# call, and capture() costs some 100-200 us. The signature is a function of
# what capture() reads: each argument's type and value, or for a tensor its
# shape, strides, dtype, device, address alignment and TENSOR_ATTRS, plus the
# current device when no token tensor is on a GPU. _fast_key() collects those
# (finer, never coarser: the M itself, the address mod ALIGN), so the calls
# of one key have one signature. What that signature settled to is still read
# from _settled at every call. An argument it cannot key (a dict, a numpy
# value, a tensor attribute of another type) falls back to capture().


class _NoKey(Exception):
    pass


_Tensor = None  # torch.Tensor, once a key is made
_PLAIN = frozenset((type(None), bool, int, str))


def _attrs(extra: dict) -> tuple:
    attrs = []
    for name in TENSOR_ATTRS:
        if name in extra:
            item = extra[name]
            if item.__class__ not in _PLAIN:
                raise _NoKey(name)
            attrs += (name, item.__class__, item)
    return tuple(attrs)


def _tensor_key(value) -> tuple:
    try:
        address = value.data_ptr() & (ALIGN - 1)
    except Exception:  # noqa: BLE001  meta, no storage: capture() takes 0
        address = None
    extra = value.__dict__
    return (
        value.__class__,
        value.shape,
        value.stride(),
        value.dtype,
        value.device,
        address,
        _attrs(extra) if extra else (),
    )


def _put(value, add) -> None:
    """Append what capture() reads of the non-tensor ``value``."""
    cls = value.__class__
    add(cls)
    if cls in _PLAIN:
        add(value)
    elif isinstance(value, _Tensor):
        add(_tensor_key(value))
    elif cls is tuple or cls is list:
        add(len(value))
        for item in value:
            _put(item, add)
    elif isinstance(value, enum.Enum):
        add(value.name)
    elif isinstance(value, int):
        add(int(value))
    elif isinstance(value, float):
        add(repr(float(value)))  # as FloatSpec: tells -0.0 from 0.0
    elif cls.__module__ == "torch" and cls.__name__ in ("dtype", "device"):
        add(str(value))
    elif hasattr(cls, "__members__") and hasattr(value, "value"):
        add(int(value.value))  # a pybind11 enum
    elif cls is dict or cls.__module__ == "numpy":
        raise _NoKey(cls.__name__)
    # Anything else is Opaque by its class alone.


def _fast_key(args: tuple, kwargs: dict, tokens: tuple) -> tuple:
    out = [len(args), *kwargs]
    add = out.append
    tensor, plain = _Tensor, _PLAIN
    for values in (args, kwargs.values()):
        for value in values:
            # Inlined for the common cases: tensors, None, ints, bools.
            cls = value.__class__
            if cls is tensor:  # _tensor_key(), inlined
                try:
                    address = value.data_ptr() & (ALIGN - 1)
                except Exception:  # noqa: BLE001  meta, no storage
                    address = None
                extra = value.__dict__
                add(
                    (
                        cls,
                        value.shape,
                        value.stride(),
                        value.dtype,
                        value.device,
                        address,
                        _attrs(extra) if extra else (),
                    )
                )
            elif cls in plain:
                add(cls)
                add(value)
            else:
                _put(value, add)
    for index, name in tokens:
        value = args[index] if index < len(args) else kwargs.get(name)
        if isinstance(value, tensor) and value.device.type == "cuda":
            break
    else:
        # capture() takes the current device's arch and CUs: key on it too.
        import torch

        try:
            add(torch.cuda.current_device())
        except Exception:  # noqa: BLE001  no device
            add(None)
    return tuple(out)


class _Captured:
    """The signatures of an entry's calls by fast key: a CallSignature, or
    ``_NOT_WARMED_UP`` for a call no replay can remake (``Unreplayable``,
    e.g. M=0). Bounded: cleared when full."""

    MAX = 4096

    def __init__(self, site):
        self.site = site
        positional = []
        for name, parameter in site[1].parameters.items():
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                break
            positional.append(name)
        # (position, name) of each token parameter; past the positional ones
        # (keyword-only, in **kwargs) it is passed by name alone.
        never = 1 << 30
        self.tokens = tuple(
            (positional.index(t) if t in positional else never, t)
            for t in site[0].tokens
        )
        self.known: dict = {}

    def __call__(self, args: tuple, kwargs: dict):
        global _Tensor
        if _Tensor is None:
            import torch

            _Tensor = torch.Tensor
        try:
            key = _fast_key(args, kwargs, self.tokens)
            known = self.known.get(key)
        except (_NoKey, TypeError):  # TypeError: an unhashable value
            return _capture(self.site, args, kwargs)
        if known is not None:
            return known
        known = _capture(self.site, args, kwargs, keep=True)
        if known is None:  # not a function of the key: not kept
            return _NOT_WARMED_UP
        if len(self.known) >= self.MAX:
            self.known.clear()
        self.known[key] = known
        return known


def _enter(frame, captured) -> None:
    """At an outermost warm_on_entry call: what warm_up_launch() does for
    its frame, with the signature from ``captured``."""
    if _local.busy:
        return
    import torch

    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        return
    _local.busy = True
    try:
        signature = captured(frame[2], frame[3])
        if signature is _NOT_WARMED_UP:
            state = signature
        else:
            known = _settled.get(signature.digest())
            if known is None:
                state = _settle_signature(signature)
            else:
                state = _as_state(known)
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.warning(
            f"FlyDSL AOT warm-up of a {frame[1][0].name} call failed: "
            f"{type(error).__name__}: {error}"
        )
        state = _NOT_WARMED_UP
    finally:
        _local.busy = False
    frame[4] = state


def replayed_entry(name: str, *, outermost: bool = False, **declared):
    """Declare the function below as the entry ``name`` (fields of
    :class:`Entry`); its calls are noted for :func:`warm_up_launch`.
    ``outermost``: a call inside another entry call pushes no frame, as
    :func:`nested_frame_needed` decides at a call site. For an entry beneath
    a custom op whose public caller is an entry too: the caller's warm-up
    replays what the op launches, and under torch.compile, which traces the
    caller's wrapper away, the op's body is what runs and warms up."""

    def wrap(fn):
        entry = _declare(name, fn, "call", declared)
        site = (entry, inspect.signature(fn))
        captured = _Captured(site) if entry.warm_on_entry else None

        @functools.wraps(fn)
        def call(*args, **kwargs):
            # Under torch.compile dynamo traces ``fn`` alone and reads none of
            # this module's state (a guard on _ACTIVE would recompile).
            if _compiling():
                return fn(*args, **kwargs)
            active = _ACTIVE
            if active is None:
                active = _activate()
            if not active:
                return fn(*args, **kwargs)
            # _framed, inlined: this runs at every call of the entry.
            local = _local
            outer = local.call
            if outermost and outer is not None:
                return fn(*args, **kwargs)
            frame = local.call = [outer, site, args, kwargs, None]
            try:
                if (
                    entry.warm_on_entry
                    and outer is None
                    and _eager_device()
                    and _on_entry(entry)
                ):
                    _enter(frame, captured)
                return fn(*args, **kwargs)
            finally:
                local.call = outer

        _wrapped[name] = call
        return call

    return wrap


def replayed_instance(name: str, **declared):
    """Declare the class below as the instance entry ``name``: its
    constructor's signature is captured when an instance is made, and its
    constructor and public methods (and ``__call__``) run inside it. The
    first miss warms the signature unless warm_on_entry settles it at
    construction. An unsettled constructor is retried at the next method."""

    def wrap(cls):
        init = cls.__init__
        entry = _declare(name, init, "instance", declared)
        init_signature = inspect.signature(init)
        without_self = list(init_signature.parameters.values())[1:]
        site = (entry, init_signature.replace(parameters=without_self))

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            if _compiling():
                return init(self, *args, **kwargs)
            active = _ACTIVE
            if active is None:
                active = _activate()
            signature = _capture(site, args, kwargs) if active else _NOT_WARMED_UP
            if signature is _NOT_WARMED_UP:
                return init(self, *args, **kwargs)
            pending = self._flydsl_call = _Pending(entry, signature)
            return _framed(init, None, pending, (self, *args), kwargs)

        cls.__init__ = __init__

        def make(method):
            @functools.wraps(method)
            def call(self, *args, **kwargs):
                if _compiling():  # before the getattr: no guard on it
                    return method(self, *args, **kwargs)
                pending = getattr(self, "_flydsl_call", None)
                if pending is None:
                    return method(self, *args, **kwargs)
                return _framed(method, None, pending, (self, *args), kwargs)

            return call

        for attr, value in list(vars(cls).items()):
            if inspect.isfunction(value) and (
                not attr.startswith("_") or attr == "__call__"
            ):
                setattr(cls, attr, make(value))
        _wrapped[name] = cls
        return cls

    return wrap


# --- In-process warm-ups -----------------------------------------------------
# A launcher bound to state of this process (the gfx1250 MegaMoE's arena) is
# not remade by a replay process. Its owner warms it up in process, settled
# once per key as a signature is, and runs its calls inside a frame of that
# warm-up, so a build at a later launch is logged or, under strict mode,
# raises as inside a warmed-up entry call.


def warms_up() -> bool:
    """Whether this process warms up (as at an entry call; decided once)."""
    return _ACTIVE if _ACTIVE is not None else _activate()


class Local:
    """The settled in-process warm-up of ``what``: a frame's state."""

    __slots__ = ("what",)

    def __init__(self, what: str):
        self.what = what

    def describe(self) -> str:
        return f"{self.what} (in process)"


def warm_up_locally(settled: dict, key, what: str, build):
    """``settled[key]``: ``build()`` run once (a thread waits for one under
    way) under :func:`not_a_launch`, as a :class:`Local`, or ``_FAILED`` if it
    raised (logged; its launches build what they miss). None, asked again
    later, while this process does not warm up, under graph capture or
    ``COMPILE_ONLY``. The state is for :class:`local_frame`."""
    from . import aot_warm_up

    value = settled.get(key)
    if value is not None:
        return value
    if not warms_up():
        return None
    import torch

    if torch.cuda.is_current_stream_capturing():
        return None

    def warm_up():
        from flydsl.utils import env as fly_env

        if fly_env.compile.compile_only:
            return None
        started = time.time()

        def run():
            with not_a_launch():
                build()
            return aot_warm_up.WARMED_UP

        if aot_warm_up.guarded(what, run) != aot_warm_up.WARMED_UP:
            return _FAILED
        logger.info(
            f"FlyDSL in-process warm-up of {what} in {time.time() - started:.1f} s"
        )
        return Local(what)

    with aot_warm_up.key_lock(("local", id(settled), key)):
        value = settled.get(key)
        if value is None:
            value = warm_up()
            if value is not None:
                settled[key] = value
    return value


class local_frame:
    """``with local_frame(state)``: the block runs inside a frame of the
    in-process warm-up ``state`` (from :func:`warm_up_locally`; None: no
    frame). An entry called inside it is nested, as in an instance method."""

    __slots__ = ("outer", "state")

    def __init__(self, state):
        self.state = state

    def __enter__(self):
        if self.state is not None:
            local = _local
            self.outer = local.call
            local.call = [self.outer, None, (), {}, self.state]

    def __exit__(self, *exc):
        if self.state is not None:
            _local.call = self.outer


def target_of(name: str):
    """What a replay of the entry ``name`` calls."""
    return _wrapped[name]
