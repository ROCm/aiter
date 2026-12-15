# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm a FlyDSL op up by replaying the call its caller really makes.

Entries that pick and launch FlyDSL kernels are declared with
:func:`replayed_entry` (a function) or :func:`replayed_instance` (a class).
Their wrappers only note the call for the thread. When a launch inside such
a call misses the AOT cache (:func:`warm_up_launch`), the call's signature
(``call_signature.py``) is replayed at every token count in a separate
process (``aiter.aot.flydsl.call_replay``) and stamped in the cache
directory, so later processes skip it. A kernel still built at a launch
inside a warmed-up call is logged once, or raises
:class:`StrictCompileError` under ``AITER_FLYDSL_AOT_STRICT=1``. Otherwise
nothing here raises into a call.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

try:  # dynamo folds it as is_compiling(), without its torch.jit check
    from torch.compiler import is_dynamo_compiling as _compiling
except ImportError:  # an older torch
    from torch.compiler import is_compiling as _compiling

from .call_signature import (
    Binder,
    CallSignature,
    capture,
    covers,
    replayable,
    resolve,
)

logger = logging.getLogger("aiter")

STRICT_ENV = "AITER_FLYDSL_AOT_STRICT"
REPLAY_MODULE = "aiter.aot.flydsl.call_replay"
# Turns the warm-up of GEMM and MoE calls off, leaving the other warm-ups on.
CALLS_SWITCH = "AITER_FLYDSL_AOT_WARM_UP_CALLS"
# Former names a switch is also read under.
_SWITCH_ALIASES = {CALLS_SWITCH: ("AITER_FLYDSL_AOT_WARM_UP_SHAPES",)}


def _switched_off(entry) -> bool:
    """Whether the variable of ``entry`` (or a former name of it) is 0."""
    for name in (entry.switch, *_SWITCH_ALIASES.get(entry.switch, ())):
        if os.environ.get(name, "").strip() == "0":
            return True
    return False


@functools.cache
def _default_max_m() -> int:
    # Eight times the last padded-M tier: above it only launch geometry
    # changes, which the powers of two up to here reach.
    from aiter.moev2.shapes import _PADDED_M_TIERS

    return 8 * max(_PADDED_M_TIERS)


def strict() -> bool:
    return os.environ.get(STRICT_ENV, "").strip() == "1"


def _replaying() -> bool:
    return os.environ.get("AITER_AOT_REPLAY") == "1"


def max_m() -> int:
    """The largest token count a call is replayed at."""
    try:
        return max(1, int(os.environ["AITER_FLYDSL_AOT_WARM_UP_MAX_M"]))
    except (KeyError, ValueError):
        return _default_max_m()


# --- Entries ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Entry:
    """A replayed entry, as its decorator declares it.

    ``tokens``: parameters whose dim 0 is M (the first gives M; ``flat``
    ones have M in all dims but the last). ``maybe_tokens``: have M rows
    when they have a token dim. ``pads``: (param, rows) a caller pads M to.
    ``normalize``: (param, value) held fixed in the signature. ``scaled``:
    (param, index) tuple items that are multiples of M. ``stand_ins``:
    (param, ``module:fn``) passed for a caller's hook. ``opaque_when_set``:
    params that make the call unreplayable when set. ``tiles``: replay every
    tile edge. ``archs``: archs with a replay (empty: all). ``switch``: env
    var turning this entry's warm-up off (``CALLS_SWITCH`` by default, which
    ``AITER_FLYDSL_AOT_WARM_UP_SHAPES``, its former name, also turns off). ``prepare``/``context``/``load``:
    ``module:fn`` hooks of the replay (see ``call_replay``). ``probes``:
    ``module:fn`` the waiting process calls with the signature, on its
    device, for the answers of the replay's device probes."""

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
    tiles: bool = False
    archs: tuple = ()
    switch: str = CALLS_SWITCH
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
    "prepare": "aiter.aot.flydsl.moe:_load_host_helpers",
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
    return entry


# --- Frames: the entry call a thread is inside of ---------------------------


class _Local(threading.local):
    # call: innermost frame [outer frame, (Entry, Binder) or None for an
    # instance's constructor or method, args, kwargs, warm-up state: None
    # until settled, or the instance's _Pending].
    call = None
    busy = False  # settling a frame
    checking = False  # inside not_a_launch()


_local = _Local()
_NOT_WARMED_UP = object()  # off, skipped, under torch.compile, ...
_FAILED = object()  # its replay failed


class _Pending:
    """An instance entry's signature, captured by its constructor and warmed
    up at the first launch inside the instance that misses (``settled``:
    what that came to). Shared by every frame of the instance."""

    __slots__ = ("entry", "settled", "signature")

    def __init__(self, entry, signature):
        self.entry, self.signature, self.settled = entry, signature, None


def _state(frame):
    """A frame's warm-up state (an instance's, through its _Pending)."""
    state = frame[4]
    return state.settled if type(state) is _Pending else state


class StrictCompileError(AssertionError):
    """A FlyDSL kernel was built at a launch inside a warmed-up entry call
    (``AITER_FLYDSL_AOT_STRICT=1``)."""


def warm_up_launch(settle: bool = True):
    """Called where a launch is about to build a kernel: warm up the entry
    call this thread is inside of (outermost first, instance methods last)
    and return its settled signature, or None. ``settle=False`` only reads
    what the calls came to. Nothing raises."""
    frame = _local.call
    if frame is None or _local.checking:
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
                if pending is None:
                    state = _settle_call(*frame[1:4])
                else:
                    state = _settle_signature(entry, pending.signature)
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
            else:
                pending.settled = state
        if state is _FAILED:
            return None
        if state is not _NOT_WARMED_UP:
            return state
    return None


@contextlib.contextmanager
def not_a_launch():
    """Around a trace that builds nothing a launch waits for: no warm-up,
    no strict check."""
    before = _local.checking
    _local.checking = True
    try:
        yield
    finally:
        _local.checking = before


_reported: set = set()  # (kernel, outside a warmed-up call) logged once
_INFRASTRUCTURE = (
    os.path.dirname(os.path.abspath(__file__)) + os.sep + "aot_",
    os.path.abspath(__file__),
    os.sep + "flydsl" + os.sep + "compiler" + os.sep,
    os.sep + "kernels" + os.sep + "tensor_shim.py",
)


# The aiter package, with a trailing separator.
_AITER_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_AITER_DIR += os.sep


def _launched_by_aiter(flydsl_dir: str, skip: int = 2) -> bool:
    """Whether the innermost caller outside the AOT cache and FlyDSL is
    aiter code: a kernel of aiter's, not another package's FlyDSL kernel."""
    frame = sys._getframe(skip)
    while frame is not None:
        path = frame.f_code.co_filename
        if not path.startswith(flydsl_dir) and not any(
            part in path for part in _INFRASTRUCTURE
        ):
            return os.path.abspath(path).startswith(_AITER_DIR)
        frame = frame.f_back
    return False


def launch_origin(skip: int = 1) -> str:
    """``file:line in function`` of the innermost caller outside the AOT
    cache and FlyDSL's compiler (for logs)."""
    frame = sys._getframe(skip)
    while frame is not None:
        path = frame.f_code.co_filename
        if not any(part in path for part in _INFRASTRUCTURE):
            return f"{path}:{frame.f_lineno} in {frame.f_code.co_name}"
        frame = frame.f_back
    return "unknown"


def _warm_up_failed() -> bool:
    frame = _local.call
    while frame is not None:
        if _state(frame) is _FAILED:
            return True
        frame = frame[0]
    return False


def unwarmed_note() -> str | None:
    """For the log of a build at a launch: where it stands to the entries;
    None when the warm-up is off."""
    from . import aot_warm_up

    if not aot_warm_up.enabled() or _replaying():
        return None
    signature = warm_up_launch(settle=False)
    if signature is not None:
        return (
            f"inside a warmed-up {signature.entry} call, whose replay did not "
            f"build it; launched from {launch_origin(2)}"
        )
    frame, names = _local.call, []
    while frame is not None:
        if frame[1] is not None:
            if _switched_off(frame[1][0]):
                return None
            names.append(frame[1][0].name)
        frame = frame[0]
    if _local.call is None:
        where = "under no replayed entry"
    else:
        where = (
            f"inside a {' < '.join(reversed(names)) or 'method'} call that is "
            f"not warmed up"
        )
    return f"{where}; launched from {launch_origin(2)}"


def check_launch(
    kernel: str, what: str, settle: bool = True, build: bool = True, miss=False
) -> None:
    """Called where a launch is about to build (``build``) or trace a
    kernel, or misses the AOT cache (``miss``): raises under strict mode
    inside a warmed-up (or failed) entry call, else logs the kernel once."""
    if _local.checking or _local.busy:
        return
    signature = warm_up_launch(settle)
    if strict():
        if signature is None and _warm_up_failed():
            raise StrictCompileError(
                f"FlyDSL {what} {kernel} at a launch inside an entry call whose "
                f"warm-up failed (see the warning of that warm-up for its log)"
            )
        if signature is not None:
            raise StrictCompileError(
                f"FlyDSL {what} {kernel} at a launch after the warm-up of "
                f"{signature.describe()}"
            )
    if (kernel, signature is None) in _reported:
        return
    if signature is not None:
        _reported.add((kernel, False))
        why = (
            "did not build it"
            if build or miss
            else "cannot spare a process the trace of a kernel outside the AOT cache"
        )
        logger.warning(
            f"FlyDSL {what} {kernel} at a launch: the warm-up of "
            f"{signature.describe()} {why} "
            f"(launched from {launch_origin(2)}). Later ones of it are not "
            f"logged; {STRICT_ENV}=1 raises instead."
        )
    elif build:
        _reported.add((kernel, True))
        note = unwarmed_note()
        if note is not None:
            logger.warning(
                f"FlyDSL {what} {kernel} at a launch {note}. It is not warmed "
                f"up; later builds of it are not logged."
            )


# --- Watching FlyDSL's own trace and compile --------------------------------
# A kernel outside every AOT cache is traced/compiled by FlyDSL at a launch.
# FlyDSL has no hook for it, so these two functions are wrapped (pass-through
# ``*args, **kwargs``), once per process that warms up or runs strict.

_WATCHED = (
    ("flydsl.compiler.jit_function", "JitFunction", "_trace", "JIT trace of"),
    ("flydsl.compiler.jit_function", "MlirCompiler", "compile", "JIT compile of"),
)
_watch_lock = threading.Lock()
_watch_state = None  # None | "on" | the problem
_warn_unwarmed = False  # report JIT compiles outside entry calls


class FlyDSLNotWatched(RuntimeError):
    """Strict mode in a process whose FlyDSL cannot be watched."""


def _kernel_name(what: str, args: tuple, kwargs: dict) -> str:
    name = kwargs.get("func_name")
    if name is None and args:
        name = getattr(getattr(args[0], "func", None), "__qualname__", None)
    return str(name) if name is not None else f"({what.split()[1]})"


def _watcher(original, what: str, build: bool):
    import flydsl
    from flydsl.utils import env as fly_env

    # The compile runs under FlyDSL's artifact lock, which a replay would
    # wait for: it only reads what the trace before it settled. The trace
    # (JitFunction._trace, FlyDSL 0.5.x) holds no file lock: it runs before
    # the artifact lookup and compile_lock, inside a thread-local MLIR
    # context, and under ktrace's in-process name lock only with ktrace on,
    # where other threads' traces wait for the replay as well. The replay is
    # a process of its own and takes none of these.
    settle = not build
    flydsl_dir = os.path.dirname(os.path.abspath(flydsl.__file__)) + os.sep

    @functools.wraps(original)
    def watched(*args, **kwargs):
        # Outside an entry call, only a compile that aiter code launched is
        # logged as not warmed up: other packages' FlyDSL kernels are not
        # aiter's to warm up.
        if (
            _local.call is not None
            or (build and _warn_unwarmed and _launched_by_aiter(flydsl_dir))
        ) and not fly_env.compile.compile_only:
            check_launch(_kernel_name(what, args, kwargs), what, settle, build)
        return original(*args, **kwargs)

    return watched


def _unwatched(why: str) -> str:
    try:
        import flydsl

        version = getattr(flydsl, "__version__", "?")
    except ImportError:
        version = "not installed"
    return (
        f"FlyDSL {version} cannot be watched ({why}): a kernel outside the AOT "
        f"cache is not warmed up, and strict mode does not see it"
    )


def watch_flydsl() -> str | None:
    """Wrap FlyDSL's trace and compile, once per process. Returns None, or
    what is wrong with this FlyDSL (logged once)."""
    global _watch_state
    with _watch_lock:
        if _watch_state is not None:
            return None if _watch_state == "on" else _watch_state
        try:
            wrappers = []
            for module_name, cls_name, attr, what in _WATCHED:
                owner = getattr(importlib.import_module(module_name), cls_name)
                raw = inspect.getattr_static(owner, attr)
                if not callable(getattr(owner, attr)):
                    raise TypeError(f"{cls_name}.{attr} is not callable")
                build = attr == "compile"
                if isinstance(raw, (classmethod, staticmethod)):
                    wrapper = type(raw)(_watcher(raw.__func__, what, build))
                else:
                    wrapper = _watcher(raw, what, build)
                wrappers.append((owner, attr, wrapper))
        except Exception as error:  # noqa: BLE001  another FlyDSL, or none
            _watch_state = _unwatched(f"{type(error).__name__}: {error}")
            quiet = importlib.util.find_spec("flydsl") is None
            logger.log(logging.DEBUG if quiet else logging.WARNING, _watch_state)
            return _watch_state
        for owner, attr, wrapper in wrappers:
            setattr(owner, attr, wrapper)
        _watch_state = "on"
        return None


# --- The warm-up of signatures ----------------------------------------------

# (digest, cache dir) -> _Settled; and the keys whose replay ran or was found
# stamped (the others are calls one of these covers).
_settled: dict = {}
_replayed: list = []
_reported_unreplayable: set = set()


@dataclasses.dataclass(frozen=True)
class _Settled:
    signature: CallSignature
    outcome: str
    env: tuple = ()  # the variables the replay held under, with their values

    def holds(self) -> bool:
        return all(os.environ.get(name) == value for name, value in self.env)


def _enabled(entry: Entry) -> bool:
    from . import aot_warm_up

    return aot_warm_up.enabled() and not _switched_off(entry)


def _root() -> str | None:
    from .aot_cache import cache_root

    try:
        return str(cache_root())
    except Exception:  # noqa: BLE001  no device: the warm-up says so itself
        return None


def _known(signature: CallSignature) -> _Settled | None:
    """The settled warm-up that made ``signature``'s call: its own, or one
    that covers it, under this cache directory and environment."""
    root = _root()
    settled = _settled.get((signature.digest(), root))
    if settled is not None and settled.holds():
        return settled
    for digest, held_root in _replayed:
        settled = _settled.get((digest, held_root))
        if (
            settled is not None
            and held_root == root
            and settled.holds()
            and covers(settled.signature, signature)
        ):
            return settled
    return None


def _stamp_of(signature: CallSignature) -> Path:
    """Base name of the stamps, lock, signature file and log of a replay."""
    from .aot_cache import cache_root, fingerprint

    name = f"call-{signature.entry}-{signature.digest()}.done"
    return cache_root() / fingerprint() / "warm_up" / name


def _pending(signature: CallSignature):
    """(outcome without a replay, the variables a valid stamp holds under),
    or (stamp, arch, cu) of the replay to run."""
    from aiter.jit.utils.build_targets import base_gfx_arch

    from . import aot_warm_up

    entry = ENTRIES[signature.entry]
    what = f"{signature.entry} {signature.digest()}"
    device = aot_warm_up._replay_device(what)
    if not isinstance(device, tuple):
        return device, ()
    arch, cu = device
    called = dict(signature.device)
    if called and (
        base_gfx_arch(str(called.get("arch"))) != base_gfx_arch(arch)
        or called.get("cu_num") != cu
    ):
        # The call's tensors are on another device than the current one,
        # whose arch and CU count the AOT cache files entries under.
        return (
            aot_warm_up._skipped(
                what,
                f"the call is on a {called.get('arch')} with {called.get('cu_num')} "
                f"CUs, the current device a {arch} with {cu}",
                logging.INFO,
            ),
            (),
        )
    if entry.archs and base_gfx_arch(arch) not in entry.archs:
        return aot_warm_up.NO_JOB, ()
    opaque = [name for name, spec in signature.args if not replayable(spec)]
    if opaque:
        if signature.entry not in _reported_unreplayable:
            _reported_unreplayable.add(signature.entry)
            logger.info(
                f"FlyDSL AOT warm-up of a {signature.entry} call skipped: "
                f"{', '.join(opaque)} cannot be remade by a replay"
            )
        return aot_warm_up.SKIPPED, ()
    stamp = _stamp_of(signature)
    valid = aot_warm_up.valid_stamp(stamp)
    if valid is not None:
        return aot_warm_up.ALREADY_WARMED_UP, _env_of(aot_warm_up.read_deps(valid))
    stamped = aot_warm_up._stamped(stamp)
    if stamped:
        return stamped, ()
    if not aot_warm_up._writable(stamp):
        return aot_warm_up._read_only_skipped(what, stamp), ()
    return stamp, arch, cu


def _env_of(deps: dict | None) -> tuple:
    return tuple(sorted((deps or {}).get("env", {}).items()))


def _settle_env(stamp: Path) -> tuple:
    """The variables the valid stamp of ``stamp`` holds under (after a
    replay of this process or another)."""
    from . import aot_warm_up

    valid = aot_warm_up.valid_stamp(stamp)
    return _env_of(aot_warm_up.read_deps(valid) if valid is not None else None)


def warm_up_signature(signature: CallSignature) -> str | None:
    """Warm ``signature`` up for the current GPU, once per process: replayed
    unless it has a valid stamp. Returns an ``aot_warm_up`` outcome (None
    under ``COMPILE_ONLY``). Nothing raises."""
    from . import aot_warm_up

    key = (signature.digest(), _root())
    known = _known(signature)
    if known is not None:
        return known.outcome
    with aot_warm_up.key_lock(("call", *key)):
        known = _known(signature)  # settled while this thread waited
        if known is not None:
            return known.outcome
        try:
            pending = _pending(signature)
            if len(pending) == 3:
                outcome = _replay(signature, *pending)
                env = ()
                if outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
                    env = _settle_env(pending[0])
            else:
                outcome, env = pending
        except Exception as error:  # noqa: BLE001  launches build what they miss
            logger.warning(
                f"FlyDSL AOT warm-up of {signature.describe()} failed: "
                f"{type(error).__name__}: {error}"
            )
            outcome, env = aot_warm_up.FAILED, ()
        if outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
            _settled[key] = _Settled(signature, outcome, env)
            _replayed.append(key)
        elif outcome is not None:  # None (COMPILE_ONLY): asked again
            _settled[key] = _Settled(signature, outcome)
        return outcome


def _replay(signature: CallSignature, stamp: Path, arch: str, cu: int) -> str:
    """Run the replay unless another process runs it; then wait for that.
    One deadline, ``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` from now, bounds the
    wait for the lock, the wait for a replay slot and the replay together.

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
    """Replay ``signature`` in a process of its own (its lock held), ended at
    ``deadline``, and stamp what the process answered. ``SKIPPED``, with
    nothing stamped, if no replay slot came free before the deadline, if
    less than ``_MIN_SHARE`` of the timeout was left for the replay, or if a
    replay that had less than ``_FULL_SHARE`` of it timed out: the waits
    took that time, and a later process runs the replay again."""
    from . import aot_warm_up

    what = f"{signature.entry} {signature.digest()}"
    timeout = aot_warm_up._timeout()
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
            limit = deadline - time.time()
            if limit < aot_warm_up._MIN_SHARE * timeout:
                return aot_warm_up._skipped(
                    what,
                    f"{max(limit, 0.0):.0f} s of the {timeout:.0f} s limit were "
                    f"left after waiting for the lock and a replay slot",
                )
            code, took, command, log = aot_warm_up.run_replay(
                REPLAY_MODULE,
                arch,
                cu,
                stamp.with_suffix(".log"),
                ("--results", str(results), "--spec", str(spec)),
                workers=aot_warm_up._workers(),
                timeout=limit,
            )
            if (
                isinstance(code, str)
                and code.startswith(aot_warm_up.TIMED_OUT)
                and limit < aot_warm_up._FULL_SHARE * timeout
            ):
                return aot_warm_up._skipped(
                    what,
                    f"its replay timed out after {limit:.0f} s, short of the "
                    f"{timeout:.0f} s limit, which waiting took (not recorded "
                    f"as a failure; see {log})",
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

# None before the first entry call; True when this process warms up or runs
# strict (wrappers note their calls); False otherwise (calls pass through).
_ACTIVE = None
_active_lock = threading.Lock()


def _unlock_in_child() -> None:
    """A fork copies held locks without the thread that would release them."""
    global _active_lock, _watch_lock, _ACTIVE, _watch_state
    _active_lock, _watch_lock = threading.Lock(), threading.Lock()
    if _watch_state != "on":
        _watch_state, _ACTIVE = None, None


os.register_at_fork(after_in_child=_unlock_in_child)


def _activate() -> bool:
    """At the first entry call: whether entry calls are noted; if so,
    FlyDSL's trace and compile are watched from here on.

    Decided once per process, from ``AITER_FLYDSL_AOT_WARM_UP`` (and the
    variables of ``aot_warm_up.enabled``) and ``AITER_FLYDSL_AOT_STRICT`` as
    they are at that call: the wrappers read no variable per call. Setting
    them later can still turn the warm-up of a call off (each capture asks
    ``_enabled``) and strict mode off, but not on: a process whose first
    entry call found both off passes every call straight on."""
    global _ACTIVE, _warn_unwarmed
    from . import aot_warm_up

    with _active_lock:
        if _ACTIVE is None:
            if _replaying() or importlib.util.find_spec("flydsl") is None:
                # A replay, or no FlyDSL (optional on some installs): no
                # kernel to warm up, and wrappers pass calls straight on.
                _ACTIVE = False
            else:
                warms, checks = aot_warm_up.enabled(), strict()
                _ACTIVE = warms or checks
                if _ACTIVE:
                    _warn_unwarmed = warms
                    problem = watch_flydsl()
                    if problem and checks:
                        _ACTIVE = None  # the next call raises as well
                        raise FlyDSLNotWatched(f"{STRICT_ENV}=1: {problem}")
        return bool(_ACTIVE)


# Signatures of one entry a process replays at most: far more means a
# parameter follows M without being declared a token one.
_MAX_SIGNATURES = 256
_signatures_of_entry: dict = {}
_reported_capped: set = set()


def _may_replay(entry: Entry, signature: CallSignature) -> bool:
    seen = _signatures_of_entry.setdefault(entry.name, set())
    if len(seen) < _MAX_SIGNATURES or signature.digest() in seen:
        seen.add(signature.digest())
        return True
    if entry.name not in _reported_capped:
        _reported_capped.add(entry.name)
        logger.warning(
            f"FlyDSL AOT warm-up: {_MAX_SIGNATURES} call signatures of "
            f"{entry.name}; further ones are not warmed up. A parameter may "
            f"follow the token count undeclared: {signature.describe()}"
        )
    return False


def _capture(site: tuple, args: tuple, kwargs: dict):
    """The signature of the entry call, or ``_NOT_WARMED_UP``. (The wrappers
    push no frame under torch.compile.)"""
    entry, binder = site
    if not _enabled(entry):
        return _NOT_WARMED_UP
    try:
        bound = binder.bind(args, kwargs)
        device = _device_info(_call_device(entry, bound))
        return capture(entry.name, entry, bound, device, max_m())
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.debug(
            f"FlyDSL AOT warm-up: no signature of a {entry.name} call: {error}"
        )
        return _NOT_WARMED_UP


def _settle_call(site: tuple, args: tuple, kwargs: dict):
    """The settled signature of the entry call, ``_FAILED`` or
    ``_NOT_WARMED_UP``."""
    signature = _capture(site, args, kwargs)
    if signature is _NOT_WARMED_UP:
        return signature
    return _settle_signature(site[0], signature)


def _settle_signature(entry: Entry, signature: CallSignature):
    """``signature`` warmed up: its settled signature (or one that covers
    it), ``_FAILED`` or ``_NOT_WARMED_UP``."""
    from . import aot_warm_up

    if _known(signature) is None and not _may_replay(entry, signature):
        return _NOT_WARMED_UP
    outcome = warm_up_signature(signature)
    if outcome == aot_warm_up.FAILED:
        return _FAILED
    if outcome not in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        return _NOT_WARMED_UP
    known = _known(signature)
    return known.signature if known is not None else signature


def _framed(fn, site, signature, args, kwargs):
    """Run ``fn`` with a frame of this thread pushed."""
    local = _local
    outer = local.call
    local.call = [outer, site, args, kwargs, signature]
    try:
        return fn(*args, **kwargs)
    finally:
        local.call = outer


def replayed_entry(name: str, **declared):
    """Declare the function below as the entry ``name`` (fields of
    :class:`Entry`); its calls are noted for :func:`warm_up_launch`."""

    def wrap(fn):
        entry = _declare(name, fn, "call", declared)
        site = (entry, Binder(fn))

        @functools.wraps(fn)
        def call(*args, **kwargs):
            # Under torch.compile dynamo traces ``fn`` alone and reads none of
            # this module's state.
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
            local.call = [outer, site, args, kwargs, None]
            try:
                return fn(*args, **kwargs)
            finally:
                local.call = outer

        call.__wrapped_entry__ = name
        _wrapped[name] = call
        return call

    return wrap


def replayed_instance(name: str, **declared):
    """Declare the class below as the instance entry ``name``: its
    constructor's signature is captured when an instance is made, and its
    constructor and public methods (and ``__call__``) run inside it. The
    first launch inside them that misses warms the signature up, as at a
    function entry: an instance whose entries are all on disk (a prebuilt
    image) starts no replay."""

    def wrap(cls):
        init = cls.__init__
        entry = _declare(name, init, "instance", declared)
        site = (entry, Binder(init, skip_self=True))

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            if _compiling():
                return init(self, *args, **kwargs)
            active = _ACTIVE
            if active is None:
                active = _activate()
            signature = _NOT_WARMED_UP
            if active:
                try:
                    signature = _capture(site, args, kwargs)
                except Exception as error:  # noqa: BLE001  it goes on without it
                    logger.warning(f"FlyDSL AOT warm-up of a {name} instance: {error}")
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
        cls.__wrapped_entry__ = name
        _wrapped[name] = cls
        return cls

    return wrap


def target_of(name: str):
    """What a replay of the entry ``name`` calls."""
    return _wrapped[name]
