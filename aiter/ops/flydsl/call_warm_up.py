# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm a FlyDSL op up by replaying the call its caller really makes.

The public entries that pick and launch FlyDSL kernels (the fused-MoE
entries, the GEMMs, ``MegaMoEV2``) are declared where they are defined, by
:func:`replayed_entry` (a function) or :func:`replayed_instance` (a class).
A call of one has a *call signature* (``call_signature.py``): every
parameter of the entry, the token count M left out, and the device. A
warm-up of a signature builds the AOT entries a call with it can launch at
any token count, by replaying it (``aiter.aot.flydsl.call_replay``: the
entry's own function on FakeTensors under ``COMPILE_ONLY``, in a process of
its own), and stamps it in the AOT cache directory; another process with
the same call finds the stamp and replays nothing.

When a signature is warmed up:

* **Before serving, by the caller** (:func:`warm_up`, :func:`warm_up_calls`,
  :func:`warm_up_recorded`): the calls a model makes, or those the last
  run of this cache directory made, replayed in one process, side by side.
  A server calls one while it starts; no request then waits for a replay.
* **Otherwise at the first launch that misses**: the first launch of a
  process that finds no entry on disk inside an entry call replays that
  call's signature and waits for it (a ``MegaMoEV2`` instance: when it is
  made), then looks again. That launch is outside every lock of the AOT
  cache, and waits only for a replay of its own signature: calls of other
  signatures, in other threads or other ranks, replay side by side
  (``aot_warm_up.replay_slot`` bounds how many).

The wrapper of an entry only notes the call for the thread (a frame: its
arguments as they were passed) and reads nothing of it; the signature is
made where a launch is about to build (:func:`warm_up_launch`). A call
whose kernels are loaded or on disk, or that launches no FlyDSL kernel,
never makes one.

A kernel that is still built, traced or compiled at a launch:

* inside a warmed-up call is one its replay did not build: a WARNING names
  it once (and the launch builds it), and ``AITER_FLYDSL_AOT_STRICT=1``
  raises :class:`StrictCompileError` instead, for validation and CI;
* outside every warmed-up call (a launch under no entry, an entry whose
  warm-up is off, skipped or failed) is built as before, and a WARNING
  names the first build of each kernel and where it was launched from.

Nothing else here raises into a call: a warm-up that cannot run or fails is
logged, and the call launches (and builds) as it would without it.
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
from pathlib import Path

try:  # dynamo folds it as is_compiling(), without its torch.jit check
    from torch.compiler import is_dynamo_compiling as _compiling
except ImportError:  # an older torch
    from torch.compiler import is_compiling as _compiling

from aiter.aot.flydsl import env as aot_env
from aiter.aot.flydsl.env import env_flag

from .call_signature import (  # noqa: F401  (re-exported: the replay, tests)
    Binder,
    CallSignature,
    Opaque,
    StandIn,
    TensorSpec,
    TokenMultiple,
    Unreplayable,
    capture,
    covers,
    remake,
    remake_call,
    replayable,
    resolve,
    spec_of,
)

logger = logging.getLogger("aiter")

STRICT_ENV = aot_env.STRICT
MAX_M_ENV = aot_env.WARM_UP_MAX_M
REPLAY_MODULE = "aiter.aot.flydsl.call_replay"

# The largest token count a call is replayed at, by default: eight times
# the last tier of ``get_padded_M`` (``aiter.moev2.shapes._PADDED_M_TIERS``;
# every M above that tier is served with its rows, and only M-dependent
# launch geometry changes, which the powers of two up to here reach).
_MAX_M_TIERS = 8


@functools.cache
def _default_max_m() -> int:
    from aiter.moev2.shapes import _PADDED_M_TIERS

    return _MAX_M_TIERS * max(_PADDED_M_TIERS)


def strict() -> bool:
    return env_flag(STRICT_ENV, False)


def max_m() -> int:
    """The largest token count a call is replayed at
    (``AITER_FLYDSL_AOT_WARM_UP_MAX_M``)."""
    return aot_env.env_int(MAX_M_ENV, _default_max_m(), minimum=1)


# --- Entries ---------------------------------------------------------------

# The modules that define an entry: importing them declares their entries
# (:func:`entries`). A test holds this list to the decorators in the tree.
ENTRY_MODULES = (
    "aiter.fused_moe",
    "aiter.moev2.api",
    "aiter.ops.gemm_op_a8w8",
    "aiter.ops.batched_gemm_op_a8w8",
    "aiter.ops.gemm_op_a4w4",
    "aiter.tuned_gemm",
    "aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2",
)


@dataclasses.dataclass(frozen=True)
class Entry:
    """An entry whose calls are replayed, as its decorator declares it.

    ``module``, ``qualname``: the function (for ``kind="instance"``, the
    class) the replay calls: the one the decorator wraps, which may sit
    beneath the public name's own decorators. Every parameter name below is
    checked against the function's own when it is declared.

    ``tokens``: the parameters whose dimension 0 is the token count M, the
    first of them the one M is read from (the others may be padded:
    ``call_signature.token_dim``); those also in ``flat`` have the tokens in
    all their dimensions but the last (``[..., K]`` activations a GEMM
    flattens). ``maybe_tokens``: those that have a token dimension when they
    have M rows (an activation scale per token, or a per-tensor one).
    ``pads``: (parameter, rows) pairs: a ``tokens`` parameter the callers
    pad to whole blocks of that many rows (M rounded up to it), where the
    entry knows the block; one it does not declare is read off the call
    (``call_signature.token_dim``), which a single call may leave open.
    ``normalize``: (parameter, value) pairs the signature holds that value
    for (a MegaMoE instance's rank: the kernels take the rank at launch).
    ``scaled``: (parameter, index) pairs: an item of a tuple parameter that
    a caller sets to a whole multiple of the token count (``_config_shape``:
    the config of ``topk * M`` tokens at top-1), which the signature holds
    as that multiple (``call_signature.TokenMultiple``), so that one
    signature serves every M and a replay at M passes the multiple of it.
    ``stand_ins``: (parameter, ``module:function``) pairs: a hook of the
    caller's (a closure no replay can remake) that the replay passes that
    function for, where the call sets it. ``opaque_when_set``: parameters
    that, when set, make the call one no replay remakes (the EP scatter
    context: an arena address and this step's shape), so it is not warmed
    up and its launches build what they miss.

    ``tiles``: its kernels follow M's tile counts (a GEMM's), so a replay
    names every tile edge. ``archs``: the archs with a replay (empty: every
    arch). ``switch``: the variable that turns its warm-up off, besides
    ``AITER_FLYDSL_AOT_WARM_UP``. ``prepare``: ``module:function(arch,
    cu_num)`` a replay calls once before it names anything (a C++ helper its
    workers would each build). ``context``: ``module:function`` returning a
    context manager a replay runs each call in (stand-ins for host queries
    of the live device). ``load``: for an instance,
    ``module:function(instance)`` that requests every kernel the instance
    may launch.

    The tuned tables an entry's host code reads are not declared: a replay
    records those it reads (``aiter.jit.core.AITER_CONFIG.reads``) and its
    stamp holds them."""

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
    switch: str = aot_env.WARM_UP_SHAPES
    prepare: str | None = None
    context: str | None = None
    load: str | None = None

    def parameters(self) -> tuple:
        """Every parameter name the declaration refers to."""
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


# Declared entries by name, the function each one's wrapper wraps, and its
# site (the Entry and the binder of its parameters).
ENTRIES: dict = {}
_wrapped: dict = {}
_sites: dict = {}


def entries() -> dict:
    """Every entry, by name (their modules imported; one whose module does
    not import here, for want of an optional package, is not there)."""
    for module in ENTRY_MODULES:
        try:
            importlib.import_module(module)
        except ImportError as error:
            logger.debug(f"FlyDSL AOT warm-up: no entries of {module}: {error}")
    return dict(ENTRIES)


def ordinary_stage2(*, ordinary_stage2, stage2_args, stage2_kwargs):
    """What a replay passes for a caller's ``_stage2_override``: it launches
    the stage 2 the runtime picked, which such a caller launches later
    itself (``fused_moe_run_stage2``) or replaces by kernels of its own (a
    fused collective's, which its own first launch builds)."""
    return ordinary_stage2(*stage2_args, **stage2_kwargs)


# What a replay of any fused-MoE entry needs; each entry declares its own
# parameters beside it.
ORDINARY_STAGE2 = f"{__name__}:ordinary_stage2"
MOE_REPLAY = dict(
    prepare="aiter.aot.flydsl.moe:_load_host_helpers",
    context="aiter.aot.flydsl.call_replay:host_context",
)


def _declare(name: str, fn, kind: str, declared: dict) -> Entry:
    """The entry ``fn`` is declared as: every parameter it names must be one
    of ``fn`` (a rename would otherwise leave M unread, and the call
    replayed at one token count)."""
    entry = Entry(name, fn.__module__, fn.__qualname__, kind=kind, **declared)
    if kind == "instance":
        entry = dataclasses.replace(entry, qualname=fn.__qualname__.rpartition(".")[0])
    parameters = inspect.signature(fn).parameters
    unknown = [p for p in entry.parameters() if p not in parameters]
    if unknown:
        raise TypeError(
            f"the entry {name!r} ({fn.__module__}.{fn.__qualname__}) declares "
            f"{', '.join(unknown)}, which it has no parameter for"
        )
    if kind == "call" and not entry.tokens:
        raise TypeError(f"the entry {name!r} declares no token parameter")
    unpadded = [p for p, _ in entry.pads if p not in entry.tokens]
    if unpadded:
        raise TypeError(
            f"the entry {name!r} declares the padding of {', '.join(unpadded)}, "
            f"which it declares no token parameter"
        )
    known = ENTRIES.get(name)
    if known is not None and (known.module, known.qualname) != (
        entry.module,
        entry.qualname,
    ):
        raise ValueError(
            f"the entry name {name!r} is taken by {known.module}.{known.qualname}"
        )
    ENTRIES[name] = entry
    return entry


# --- Frames: the entry call a thread is inside of ---------------------------


class _Local(threading.local):
    """Of a thread: ``call``, the innermost entry call it is inside of (a
    frame: [the frame of the call around it, the entry's site (Entry,
    binder) or None for a method of a warmed-up instance, args, kwargs,
    what its warm-up came to]); ``busy``, while it settles one;
    ``checking``, inside a trace that builds nothing (``not_a_launch``);
    ``collecting``, the calls :func:`warm_up` gathers instead of making."""

    call = None
    busy = False
    checking = False
    collecting = None


_local = _Local()
# What a frame's warm-up came to, once a launch asked: one of these, or the
# settled signature of the call (None until a launch asks).
_NOT_WARMED_UP = object()  # off, skipped, no job, under torch.compile, ...
_FAILED = object()  # its replay failed: that of a call inside it would too
# What strict mode found, also where the error raised was caught on the way.
_violations: list = []


class StrictCompileError(AssertionError):
    """A FlyDSL kernel was built at a launch inside a warmed-up entry call
    (``AITER_FLYDSL_AOT_STRICT=1``)."""


class _Collected(BaseException):
    """Raised by an entry's wrapper for :func:`warm_up`, which gathers the
    call instead of making it (no ``except Exception`` on the way keeps
    it)."""


def violations() -> list:
    """The launches strict mode refused so far: (kernel, signature) pairs."""
    return list(_violations)


def warm_up_launch(settle: bool = True):
    """Called where a launch is about to build, trace or compile a kernel
    (it found no entry on disk), outside the locks of the cache it launches
    through: warm up the entry call this thread is inside of, and return
    the signature of that warmed-up call (None: the launch is part of no
    warmed-up call, and builds what it misses). The entries a replay built
    are on disk when this returns.

    The outermost entry call that warms up is the one replayed; one that
    does not (the warm-up off or skipped, a call no signature can be made
    of) leaves the calls it makes theirs. A method of a warmed-up instance
    comes after the entry calls it makes (which warm themselves up). Each
    call is asked once. ``settle=False`` only reads what the calls came to
    (for a caller that holds a lock a replay would wait for). Nothing
    raises."""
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
        frames = (*reversed(calls), *methods)  # the outermost call first
    for frame in frames:
        state = frame[4]
        if state is None:
            if not settle or _local.busy:
                continue
            _local.busy = True
            try:
                state = _settle_call(*frame[1:4])
            except Exception as error:  # noqa: BLE001  the launch goes on without it
                logger.warning(
                    f"FlyDSL AOT warm-up of a {frame[1][0].name} call failed: "
                    f"{type(error).__name__}: {error}"
                )
                state = _NOT_WARMED_UP
            finally:
                _local.busy = False
            frame[4] = state
        if state is _FAILED:
            return None
        if state is not _NOT_WARMED_UP:
            return state
    return None


@contextlib.contextmanager
def not_a_launch():
    """Around a trace that builds nothing a launch waits for (the AOT
    cache's ``verify`` mode traces an entry it found, to compare): no
    warm-up is asked for it, and strict mode does not refuse it."""
    before = _local.checking
    _local.checking = True
    try:
        yield
    finally:
        _local.checking = before


# Kernels whose build at a launch was reported (once each).
_reported: set = set()
_INFRASTRUCTURE = (
    os.path.dirname(os.path.abspath(__file__)) + os.sep + "aot_",
    os.path.abspath(__file__),
    os.sep + "flydsl" + os.sep + "compiler" + os.sep,
    os.sep + "kernels" + os.sep + "tensor_shim.py",
)


def launch_origin(skip: int = 1) -> str:
    """``file:line in function`` of the code that launched the kernel a
    build is reported for: the innermost caller outside the AOT cache, this
    module and FlyDSL's compiler. For a log line only."""
    frame = sys._getframe(skip)
    while frame is not None:
        path = frame.f_code.co_filename
        if not any(part in path for part in _INFRASTRUCTURE):
            return f"{path}:{frame.f_lineno} in {frame.f_code.co_name}"
        frame = frame.f_back
    return "unknown"


def _warm_up_failed() -> bool:
    """Whether an entry call this thread is inside of had a replay that
    failed."""
    frame = _local.call
    while frame is not None:
        if frame[4] is _FAILED:
            return True
        frame = frame[0]
    return False


def unwarmed_note() -> str | None:
    """For the log of a build at a launch that is part of no warmed-up
    call: where it stands to the entries and where it was launched from.
    None where nothing is to be said: the warm-up is off (for the process,
    or for an entry the launch is inside of)."""
    from . import aot_warm_up

    if not aot_warm_up.enabled() or aot_env.replaying():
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
            if not env_flag(frame[1][0].switch, True):
                return None
            names.append(frame[1][0].name)
        frame = frame[0]
    if _local.call is None:
        where = "under no replayed entry (call_warm_up.replayed_entry)"
    else:
        where = (
            f"inside a {' < '.join(reversed(names)) or 'method'} call that is "
            f"not warmed up (skipped, failed or unreplayable)"
        )
    return f"{where}; launched from {launch_origin(2)}"


def check_launch(
    kernel: str, what: str, settle: bool = True, build: bool = True
) -> None:
    """Called where a launch is about to build (or trace, or compile) a
    kernel, after :func:`warm_up_launch` and another look at the disk.

    Inside a warmed-up entry call the kernel is one the replay did not
    build: ``AITER_FLYDSL_AOT_STRICT=1`` raises, and otherwise a WARNING
    names it, once. Outside one, a ``build`` (a compile: not a trace, which
    every process makes of a kernel that goes through no AOT cache) is
    named by a WARNING once a kernel, with where it was launched from,
    unless the warm-up is off; the AOT cache says so itself for its own
    builds (it passes ``build=False`` and adds :func:`unwarmed_note` to
    its own line)."""
    if _local.checking or _local.busy:
        return
    signature = warm_up_launch(settle)
    if signature is None and strict() and _warm_up_failed():
        # Strict mode holds a call to "nothing is built at a launch": a
        # replay that failed leaves its kernels to the launches.
        _violations.append((kernel, None))
        raise StrictCompileError(
            f"FlyDSL {what} {kernel} at a launch inside an entry call whose "
            f"warm-up failed (see the warning of that warm-up for its log)"
        )
    if signature is not None and strict():
        _violations.append((kernel, signature))
        raise StrictCompileError(
            f"FlyDSL {what} {kernel} at a launch after the warm-up of "
            f"{signature.describe()}"
        )
    if (kernel, signature is None) in _reported:
        return
    if signature is not None:
        _reported.add((kernel, False))
        # (A trace is of a kernel that goes through no AOT cache: every
        # process traces it, whatever a replay built.)
        why = (
            "did not build it"
            if build or "miss" in what
            else "cannot spare a process the trace of a kernel that goes "
            "through no AOT cache"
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
#
# A kernel that goes through no AOT cache is traced (and, on a miss of
# FlyDSL's own cache, compiled) by FlyDSL at a launch: a launch that builds,
# as a miss of an AOT cache is. FlyDSL has no hook for either (0.5.5; the
# API asked of it is in docs/flydsl_aot_cache.md), so the two functions are
# wrapped here, as narrowly as that can be done:
#
# * only in a process that warms up or runs strict, at its first entry call;
# * each wrapper passes its arguments through as they come (``*args,
#   **kwargs``) and keeps the descriptor kind (a classmethod stays one), so
#   a FlyDSL that adds a parameter is not broken by it;
# * the targets are looked up and checked before anything is replaced: with
#   one missing nothing is wrapped, a WARNING says so once, and strict mode
#   (whose guarantee would be void) raises.

_WATCHED = (
    # (module, class, attribute, what the launch does)
    ("flydsl.compiler.jit_function", "JitFunction", "_trace", "JIT trace of"),
    ("flydsl.compiler.jit_function", "MlirCompiler", "compile", "JIT compile of"),
)
_watch_lock = threading.Lock()
_watch = {"state": None, "originals": []}  # state: None | "on" | a problem


class FlyDSLNotWatched(RuntimeError):
    """Strict mode in a process whose FlyDSL cannot be watched."""


def _kernel_name(what: str, args: tuple, kwargs: dict) -> str:
    """The kernel a watched call is for, by what FlyDSL passes today; any
    other shape of call is named by its target."""
    name = kwargs.get("func_name")
    if name is None and args:
        func = getattr(args[0], "func", None)
        name = getattr(func, "__qualname__", None)
    return str(name) if name is not None else f"({what.split()[1]})"


def _watcher(original, what: str, build: bool):
    from flydsl.utils import env as fly_env

    # The compile runs under FlyDSL's lock of the artifact, which a replay
    # that compiles it waits for: it only reads what the trace before it
    # settled.
    settle = not build

    @functools.wraps(original)
    def watched(*args, **kwargs):
        if _local.call is not None or (build and _warn_unwarmed):
            if not fly_env.compile.compile_only:
                check_launch(_kernel_name(what, args, kwargs), what, settle, build)
        return original(*args, **kwargs)

    watched.__aiter_watch__ = original
    return watched


def watch_targets() -> list:
    """[(owner, attribute, the raw attribute, what)] of ``_WATCHED``; raises
    (naming FlyDSL's version) where one is missing or not callable."""
    targets = []
    for module_name, cls_name, attr, what in _WATCHED:
        try:
            module = importlib.import_module(module_name)
            owner = getattr(module, cls_name)
            raw = inspect.getattr_static(owner, attr)
        except ImportError as error:
            if importlib.util.find_spec("flydsl") is None:
                raise  # no FlyDSL: nothing to watch, and nothing to say
            raise FlyDSLNotWatched(_unwatched(f"{module_name}: {error}")) from None
        except AttributeError as error:
            raise FlyDSLNotWatched(_unwatched(f"{cls_name}.{attr}: {error}")) from None
        if not callable(getattr(owner, attr)):
            raise FlyDSLNotWatched(_unwatched(f"{cls_name}.{attr} is not callable"))
        targets.append((owner, attr, raw, what))
    return targets


def _unwatched(why: str) -> str:
    try:
        import flydsl

        version = getattr(flydsl, "__version__", "?")
    except ImportError:
        version = "not installed"
    return (
        f"FlyDSL {version} cannot be watched ({why}): a kernel that goes through "
        f"no AOT cache is not warmed up, and strict mode does not see it. "
        f"aiter/ops/flydsl/call_warm_up.py (_WATCHED) names what it expects"
    )


def watch_flydsl() -> str | None:
    """Wrap FlyDSL's trace and compile (see above), once per process.
    Returns None, or what is wrong with this FlyDSL (logged once)."""
    with _watch_lock:
        if _watch["state"] is not None:
            return None if _watch["state"] == "on" else _watch["state"]
        try:
            targets = watch_targets()
            wrappers = []
            for owner, attr, raw, what in targets:
                build = attr == "compile"
                if isinstance(raw, classmethod):
                    wrapper = classmethod(_watcher(raw.__func__, what, build))
                elif isinstance(raw, staticmethod):
                    wrapper = staticmethod(_watcher(raw.__func__, what, build))
                else:
                    wrapper = _watcher(raw, what, build)
                wrappers.append((owner, attr, raw, wrapper))
        except Exception as error:  # noqa: BLE001  another FlyDSL, or none
            problem = (
                str(error)
                if isinstance(error, FlyDSLNotWatched)
                else _unwatched(f"{type(error).__name__}: {error}")
            )
            _watch["state"] = problem
            quiet = isinstance(error, ImportError)  # FlyDSL is not installed
            logger.log(logging.DEBUG if quiet else logging.WARNING, problem)
            return problem
        for owner, attr, raw, wrapper in wrappers:
            setattr(owner, attr, wrapper)
            _watch["originals"].append((owner, attr, raw))
        _watch["state"] = "on"
        return None


def unwatch_flydsl() -> None:
    """Put FlyDSL's functions back (a test)."""
    with _watch_lock:
        for owner, attr, raw in reversed(_watch["originals"]):
            setattr(owner, attr, raw)
        _watch.update(state=None, originals=[])


# Whether a JIT compile outside every entry call is reported (the warm-up
# on): read at activation.
_warn_unwarmed = False


# --- The warm-up of signatures ----------------------------------------------

# (signature digest, cache directory) -> _Settled, once settled for this
# process; and the digests whose replay ran or was found stamped (the
# others are calls one of these covers).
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

    return aot_warm_up.enabled() and env_flag(entry.switch, True)


def _root() -> str | None:
    from .aot_cache import cache_root

    try:
        return str(cache_root())
    except Exception:  # noqa: BLE001  no device: the warm-up says so itself
        return None


def _known(signature: CallSignature) -> _Settled | None:
    """The settled warm-up whose replay made the call of ``signature``: its
    own, or one that covers it; under this cache directory and the
    variables it ran under."""
    root = _root()
    settled = _settled.get((signature.digest(), root))
    if settled is not None and settled.holds():
        return settled
    for digest, held_root in list(_replayed):
        settled = _settled.get((digest, held_root))
        if (
            settled is not None
            and held_root == root
            and settled.holds()
            and covers(settled.signature, signature)
        ):
            return settled
    return None


def spec_path(stamp: Path) -> Path:
    return stamp.with_suffix(".call")


def _stamp_of(signature: CallSignature, arch: str, cu: int) -> Path:
    """What the stamps of a signature's replay for the device are named
    after (``aot_warm_up.dep_stamps``: one for each set of dependencies it
    ran under), and its lock, signature file and log. What the replay
    depended on (the sources it imported, the variables they name, the
    tables it read) is a stamp's content, checked when it is found
    (``aot_warm_up.valid_stamp``)."""
    from .aot_cache import cache_root, fingerprint

    name = f"call-{signature.entry}-{signature.digest()}.done"
    return cache_root() / fingerprint() / "warm_up" / name


def _pending(signature: CallSignature):
    """(what the warm-up of ``signature`` comes to without a replay, its
    stamp if it has one): an outcome of ``aot_warm_up``, or None under
    ``COMPILE_ONLY``; or the (stamp, arch, cu) of the replay to run."""
    from aiter.jit.utils.build_targets import base_gfx_arch

    from . import aot_warm_up

    entry = ENTRIES[signature.entry]
    what = f"{signature.entry} {signature.digest()}"
    device = aot_warm_up._replay_device(what)
    if not isinstance(device, tuple):
        return device, None
    arch, cu = device
    if entry.archs and base_gfx_arch(arch) not in entry.archs:
        return aot_warm_up.NO_JOB, None
    opaque = [name for name, spec in signature.args if not replayable(spec)]
    if opaque:
        if signature.entry not in _reported_unreplayable:
            _reported_unreplayable.add(signature.entry)
            logger.info(
                f"FlyDSL AOT warm-up of a {signature.entry} call skipped: "
                f"{', '.join(opaque)} cannot be remade by a replay; its "
                f"launches build what they miss"
            )
        return aot_warm_up.SKIPPED, None
    stamp = _stamp_of(signature, arch, cu)
    stamped = aot_warm_up._stamped(stamp)
    if stamped:
        return stamped, stamp
    if not aot_warm_up._writable(stamp):
        return aot_warm_up._read_only_skipped(what, stamp, ""), None
    return stamp, arch, cu


def _settle_env(stamp: Path | None) -> tuple:
    from . import aot_warm_up

    valid = aot_warm_up.valid_stamp(stamp) if stamp is not None else None
    deps = aot_warm_up.read_deps(valid) if valid is not None else None
    return tuple(sorted((deps or {}).get("env", {}).items()))


def warm_up_signatures(signatures: list) -> list:
    """Build the entries of every call of each of ``signatures`` for the
    current GPU, each once per process: those without a valid stamp are
    replayed by one process, one after the other (one signature: the lazy
    warm-up of a call). Returns what each came to (an outcome of
    ``aot_warm_up``; None under ``COMPILE_ONLY``). A thread that meets the
    warm-up of one of its signatures under way waits for it, and for no
    other. Nothing raises."""
    from . import aot_warm_up

    root = _root()
    keys = [(signature.digest(), root) for signature in signatures]
    outcomes: dict = {}
    todo = {}
    for key, signature in zip(keys, signatures):
        known = _known(signature)
        if known is not None:
            outcomes[key] = known.outcome
        else:
            todo[key] = signature
    # One thread at a time per signature, in one order (two batches that
    # share signatures do not wait for each other in a ring).
    with contextlib.ExitStack() as held:
        for key in sorted(todo):
            held.enter_context(aot_warm_up.key_lock(("call", *key)))
        replays = {}
        for key, signature in sorted(todo.items()):
            known = _known(signature)  # settled while this thread waited
            if known is not None:
                outcomes[key] = known.outcome
                continue
            try:
                pending = _pending(signature)
            except Exception as error:  # noqa: BLE001  launches build what they miss
                logger.warning(
                    f"FlyDSL AOT warm-up of {signature.describe()} failed: "
                    f"{type(error).__name__}: {error}"
                )
                pending = (aot_warm_up.FAILED, None)
            if len(pending) == 3:
                replays[key] = (signature, *pending)
            else:
                _settle(key, signature, *pending)
                outcomes[key] = pending[0]
        if replays:
            try:
                ran = _replay(replays)
            except Exception as error:  # noqa: BLE001
                logger.warning(
                    f"FlyDSL AOT warm-up of {len(replays)} call signature(s) "
                    f"failed: {type(error).__name__}: {error}"
                )
                ran = {key: aot_warm_up.FAILED for key in replays}
            for key, outcome in ran.items():
                _settle(key, replays[key][0], outcome, replays[key][1])
                outcomes[key] = outcome
    return [outcomes[key] for key in keys]


def _settle(key, signature, outcome, stamp: Path | None = None) -> None:
    from . import aot_warm_up

    if outcome is None:  # COMPILE_ONLY: asked again
        return
    if outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        _settled[key] = _Settled(signature, outcome, _settle_env(stamp))
        _replayed.append(key)
    else:
        _settled[key] = _Settled(signature, outcome)


def warm_up_call(signature: CallSignature) -> str | None:
    """:func:`warm_up_signatures` of one signature, unless its entry's
    warm-up is off."""
    from . import aot_warm_up

    if not _enabled(ENTRIES[signature.entry]):
        return aot_warm_up.OFF
    return warm_up_signatures([signature])[0]


def _replay(replays: dict) -> dict:
    """Run the replays ``{key: (signature, stamp, arch, cu)}`` (of one
    device) and stamp them: one process for those no other process is
    replaying, then a wait for the others. Returns the outcomes by key."""
    from . import aot_warm_up

    outcomes: dict = {}
    remaining = dict(replays)
    waiting_since = aot_warm_up.now()
    while remaining:
        with contextlib.ExitStack() as held:
            mine = {}
            for key, (signature, stamp, arch, cu) in sorted(remaining.items()):
                if held.enter_context(aot_warm_up.stamp_lock(stamp, wait=False)):
                    stamped = aot_warm_up._stamped(stamp, since=waiting_since)
                    if stamped:  # another process ran it meanwhile
                        outcomes[key] = stamped
                    else:
                        mine[key] = (signature, stamp, arch, cu)
            if mine:
                outcomes.update(_replay_batch(mine))
        remaining = {k: v for k, v in remaining.items() if k not in outcomes}
        if not remaining:
            break
        # The others are another process's, under way: wait for the first
        # of them, then look at all again.
        key, (signature, stamp, arch, cu) = sorted(remaining.items())[0]
        with aot_warm_up.stamp_lock(stamp, wait=True, since=waiting_since) as locked:
            stamped = aot_warm_up._stamped(stamp, since=waiting_since)
            if stamped:
                outcomes[key] = stamped
            elif not locked and aot_warm_up.waited_too_long(waiting_since):
                outcomes[key] = aot_warm_up._skipped(
                    f"{signature.entry} {signature.digest()}",
                    f"another process held the lock of {stamp.name} too long",
                )
            elif not locked:
                # It ended without a stamp this process can take (one for
                # another environment's variables): look again, and run it.
                aot_warm_up.pause()
        remaining = {k: v for k, v in remaining.items() if k not in outcomes}
    return outcomes


def _replay_batch(batch: dict) -> dict:
    """One replay process for the signatures of ``batch`` (their stamps'
    locks held): each signature's file is written, the process names and
    builds them one after the other and answers for each in a results file,
    and each is stamped by what it came to."""
    from . import aot_warm_up

    keys = sorted(batch)
    signature, stamp, arch, cu = batch[keys[0]]
    specs = []
    for key in keys:
        each, each_stamp = batch[key][0], batch[key][1]
        path = spec_path(each_stamp)
        tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(each.to_json(), sort_keys=True) + "\n")
        os.replace(tmp, path)
        specs.append(str(path))
        logger.info(f"FlyDSL AOT warm-up of {each.describe()}")
    results = stamp.with_suffix(f".results{os.getpid()}.{threading.get_ident()}")
    results.unlink(missing_ok=True)
    try:
        with aot_warm_up.replay_slot(stamp.parent):
            code, took, command, log = aot_warm_up.run_replay(
                REPLAY_MODULE,
                arch,
                cu,
                stamp.with_suffix(".log"),
                workers=aot_warm_up._workers(),
                extra=("--results", str(results), "--spec", *specs),
            )
        try:
            answers = json.loads(results.read_text())
        except (OSError, ValueError):
            answers = {}
    finally:
        results.unlink(missing_ok=True)
    outcomes = {}
    for key, spec in zip(keys, specs):
        each, each_stamp = batch[key][0], batch[key][1]
        answer = answers.get(spec) or {}
        # The process may have ended (a crash, a timeout) after it answered
        # for some of them. One it did not answer for is a failure of the
        # sources this process imported, as far as anyone can tell: tried
        # again once one of them changed.
        each_code = answer.get("code", code if code != 0 else "no answer")
        if "deps" not in answer:
            answer["deps"] = aot_warm_up.replay_deps(aot_warm_up.imported_sources(), {})
        outcomes[key] = aot_warm_up.stamp_replay(
            each_stamp,
            f"{REPLAY_MODULE} {each.entry} {each.digest()} for {arch} cu_num={cu}",
            each_code,
            answer.get("seconds", took),
            command,
            log,
            deps=answer.get("deps"),
        )
    return outcomes


# --- Warming up before serving -----------------------------------------------


def _collect(fn, args, kwargs) -> list:
    """The outermost entry calls ``fn(*args, **kwargs)`` makes, gathered
    instead of made: [(site, args, kwargs)]."""
    global _FAST
    if _local.collecting is not None:
        raise RuntimeError("warm_up() inside warm_up()")
    _local.collecting = collected = []
    with _slow_lock:
        _slow_users[0] += 1
        _FAST = False  # every wrapper takes the path that looks
    try:
        fn(*args, **kwargs)
    except _Collected:
        pass
    finally:
        _local.collecting = None
        with _slow_lock:
            _slow_users[0] -= 1
            if not _slow_users[0]:
                _FAST = _ACTIVE is True
    return collected


def signatures_of(calls) -> list:
    """The call signatures of ``calls`` (each ``(fn, args, kwargs)``, or
    ``(fn, args)``): ``fn`` is an entry or any function above one (a public
    name, a routed op, a model's layer), or an instance entry's class with
    its constructor's arguments. A function is run as far as its first
    entry, and returns there: nothing is launched (a function that reaches
    no entry is simply run). A call whose signature cannot be made raises
    ``Unreplayable``."""
    signatures = []
    for call in calls:
        fn, args, kwargs = (*call, {})[:3]
        site = _sites.get(getattr(fn, "__wrapped_entry__", None))
        if site is not None and site[0].kind == "instance":
            # A class: its constructor's arguments are the signature (making
            # an instance is its warm-up).
            collected = [(site, args, kwargs)]
        else:
            collected = _collect(fn, args, kwargs)
        for site, each_args, each_kwargs in collected:
            entry, binder = site
            signatures.append(
                capture(
                    entry.name,
                    entry,
                    binder.bind(each_args, each_kwargs),
                    _device_info(),
                    max_m(),
                )
            )
    return signatures


def warm_up_calls(calls) -> list:
    """Warm up, before serving, every entry call of ``calls`` (as
    :func:`signatures_of` takes them) for the current GPU: the signatures
    without a valid stamp are replayed by one process, which a server
    waits for here instead of at a request. Of a function that makes
    several entry calls, the first is warmed up (the function returns
    there): name each entry call of a model. The tensors of a call need no
    data and may have any token count (``torch.empty``): only their shape,
    dtype, layout and attributes are read. Returns [(signature, what its
    warm-up came to)] (``aot_warm_up``'s outcomes; ``OFF`` where the
    warm-up is switched off). ``AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`` bounds
    the whole replay."""
    from . import aot_warm_up

    signatures = signatures_of(calls)
    on = [s for s in signatures if _enabled(ENTRIES[s.entry])]
    outcomes = dict(zip((id(s) for s in on), warm_up_signatures(on)))
    return [(s, outcomes.get(id(s), aot_warm_up.OFF)) for s in signatures]


def warm_up(fn, /, *args, **kwargs) -> str | None:
    """:func:`warm_up_calls` of the one call ``fn(*args, **kwargs)``:
    what its (first) entry call's warm-up came to; None where it reaches no
    entry."""
    outcomes = warm_up_calls([(fn, args, kwargs)])
    return outcomes[0][1] if outcomes else None


def recorded_signatures() -> list:
    """The call signatures the processes of this cache directory replayed
    for this device and bound (their files, kept beside the stamps),
    whatever became of their stamps."""
    from . import aot_warm_up

    device = aot_warm_up._replay_device("the recorded calls")
    if not isinstance(device, tuple):
        return []
    from .aot_cache import cache_root, fingerprint

    here, bound = dict(_device_info()), max_m()
    signatures = []
    for path in sorted((cache_root() / fingerprint() / "warm_up").glob("call-*.call")):
        try:
            signature = CallSignature.from_json(json.loads(path.read_text()))
            importlib.import_module(signature.module)
        except Exception as error:  # noqa: BLE001  another version's, a torn file
            logger.debug(f"FlyDSL AOT warm-up: {path} is not replayed: {error}")
            continue
        there = dict(signature.device)
        same = all(there.get(k) == here.get(k) for k in ("arch", "cu_num", "name"))
        if same and signature.max_m == bound and signature.entry in ENTRIES:
            signatures.append(signature)
    return signatures


def warm_up_recorded() -> list:
    """Warm up, before serving, every call signature an earlier process of
    this cache directory replayed for this device: after an update of aiter
    or of a tuned table (which leaves their stamps stale) one process
    replays them all here, instead of each at its first request. Returns
    as :func:`warm_up_calls` does."""
    from . import aot_warm_up

    signatures = recorded_signatures()
    on = [s for s in signatures if _enabled(ENTRIES[s.entry])]
    outcomes = dict(zip((id(s) for s in on), warm_up_signatures(on)))
    return [(s, outcomes.get(id(s), aot_warm_up.OFF)) for s in signatures]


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


def _device_info() -> tuple:
    """The device the call runs on, as the replay needs it: arch, CU count
    and name (the tuned combine table is keyed on it). (Not the size of the
    job: a replay process has no process group, so no kernel it builds is
    picked by one; an entry that takes the world size takes it as an
    argument.)"""
    try:
        import torch

        if torch.cuda.is_available():
            return _device_info_cached(torch.cuda.current_device())
    except Exception:  # noqa: BLE001  no device: the warm-up is skipped
        pass
    return ()


# --- An entry call -----------------------------------------------------------
#
# Every launch of an entry passes its wrapper, so the wrapper does nothing
# but note the call (a frame of the thread: the arguments as they were
# passed, nothing read of them). What the call is, whether it is warmed up
# and by which signature is asked only where it matters: at a launch that
# finds no entry on disk and would build one (``FlyDSLAotCache``), or that
# traces a kernel on the JIT path (``watch_flydsl``).

# None: a process before its first entry call. True: one that warms up or
# runs strict (its wrappers note their calls). False: a replay process, or
# one with the warm-up and strict mode both off when it made its first
# entry call (its wrappers call straight through; ``reconfigure`` reads the
# switches again).
_ACTIVE = None
# The wrappers' one test: ``_ACTIVE is True`` and no thread gathers calls.
_FAST = False
_slow_lock = threading.Lock()
_slow_users = [0]


def _unlock_in_child() -> None:
    """A fork while another thread holds one of this module's locks copies
    it held, and the thread that would release it is not in the child."""
    global _slow_lock, _watch_lock, _ACTIVE, _FAST
    _slow_lock, _watch_lock = threading.Lock(), threading.Lock()
    _slow_users[0] = 0
    _local.collecting = None
    # (A fork in the middle of the first entry call: the child reads the
    # switches, and watches FlyDSL, at its own first entry call.)
    if _watch["state"] != "on":
        _watch.update(state=None, originals=[])
        _ACTIVE, _FAST = None, False
    else:
        _FAST = _ACTIVE is True


os.register_at_fork(after_in_child=_unlock_in_child)


def _activate() -> bool:
    """At the first entry call of a process: whether its entry calls are
    noted. With the warm-up or strict mode on, FlyDSL's trace and compile
    are watched from here on."""
    global _ACTIVE, _FAST, _warn_unwarmed
    from . import aot_warm_up

    with _slow_lock:
        if _ACTIVE is None:
            if aot_env.replaying():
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
            _FAST = _ACTIVE is True and not _slow_users[0]
        return bool(_ACTIVE)


def reconfigure() -> None:
    """Read the warm-up's switches again at the next entry call (a test, a
    tuner that changes them after the process's first call)."""
    global _ACTIVE, _FAST
    with _slow_lock:
        _ACTIVE, _FAST = None, False


# The signatures of one entry a process replays at its launches, at most:
# a model has some tens (its layers' shapes). Far more are one caller whose
# signature follows something it should not (a tensor with a token
# dimension the entry does not declare: a signature a token count), each of
# which would stall a request for a replay.
_MAX_SIGNATURES = 256
_signatures_of_entry: dict = {}
_reported_capped: set = set()


def _may_replay(entry: Entry, signature: CallSignature) -> bool:
    seen = _signatures_of_entry.setdefault(entry.name, set())
    if len(seen) < _MAX_SIGNATURES:
        seen.add(signature.digest())
        return True
    if signature.digest() in seen:
        return True
    if entry.name not in _reported_capped:
        _reported_capped.add(entry.name)
        logger.warning(
            f"FlyDSL AOT warm-up: this process met {_MAX_SIGNATURES} call "
            f"signatures of {entry.name}; further ones are not warmed up "
            f"(their launches build what they miss). A parameter of it may "
            f"follow the token count without being declared one "
            f"(replayed_entry(tokens=...)): {signature.describe()}"
        )
    return False


def _settle_call(site: tuple, args: tuple, kwargs: dict):
    """What the warm-up of the entry call (``site``: the Entry and its
    binder) comes to: its settled signature (its own, or the one whose
    replay made this call: ``covers``), ``_FAILED``, or ``_NOT_WARMED_UP``
    (the warm-up off or skipped, under torch.compile, or a call the
    signature cannot be made of)."""
    import torch

    from . import aot_warm_up

    entry, binder = site
    if not _enabled(entry) or torch.compiler.is_compiling():
        return _NOT_WARMED_UP
    try:
        signature = capture(
            entry.name, entry, binder.bind(args, kwargs), _device_info(), max_m()
        )
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.debug(
            f"FlyDSL AOT warm-up: no signature of a {entry.name} call: {error}"
        )
        return _NOT_WARMED_UP
    if _known(signature) is None and not _may_replay(entry, signature):
        return _NOT_WARMED_UP
    outcome = warm_up_signatures([signature])[0]
    if outcome == aot_warm_up.FAILED:
        return _FAILED
    if outcome not in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        return _NOT_WARMED_UP
    known = _known(signature)
    return known.signature if known is not None else signature


def _slow_call(site, fn, args, kwargs):
    """An entry call where the wrapper's fast path is not open: the
    process's first entry call, a process that notes no calls, or while
    some thread gathers calls (:func:`warm_up`). (A call torch.compile
    traces does not get here: the wrapper calls straight through.)"""
    local = _local
    if local.collecting is not None and local.call is None:
        local.collecting.append((site, args, kwargs))
        raise _Collected
    active = _ACTIVE
    if active is None:
        active = _activate()
    if not active:
        return fn(*args, **kwargs)
    outer = local.call
    local.call = [outer, site, args, kwargs, None]
    try:
        return fn(*args, **kwargs)
    finally:
        local.call = outer


def replayed_entry(name: str, **declared):
    """Declare the function below as the entry ``name`` (``declared``: the
    fields of :class:`Entry`) and make it note its calls: a
    launch under it that finds no entry (:func:`warm_up_launch`) replays the
    call."""

    def wrap(fn):
        entry = _declare(name, fn, "call", declared)
        site = (entry, Binder(fn))

        @functools.wraps(fn)
        def call(*args, **kwargs):
            # Under torch.compile the wrapper is not there: dynamo traces
            # ``fn`` alone, and reads none of this module's state (no lock to
            # enter at a process's first entry call, no guard on ``_FAST``
            # to recompile at when it flips). Nothing is warmed up for a
            # trace anyway (``_settle_call``).
            if _compiling():
                return fn(*args, **kwargs)
            # All a call pays: its frame, set and taken down.
            if _FAST:
                local = _local
                outer = local.call
                local.call = [outer, site, args, kwargs, None]
                try:
                    return fn(*args, **kwargs)
                finally:
                    local.call = outer
            return _slow_call(site, fn, args, kwargs)

        call.__wrapped_entry__ = name
        _wrapped[name] = call
        _sites[name] = site
        return call

    return wrap


def _inside(signature):
    """The frame of a method (or the constructor) of a warmed-up instance:
    strict mode holds the launches under it to its signature."""
    return [_local.call, None, None, None, signature]


def replayed_instance(name: str, **declared):
    """Declare the class below as the instance entry ``name``: an instance
    is warmed up when it is made (once per model, before ``__init__``
    runs), by its constructor's signature; and every public method of it
    (and ``__call__``; none is listed) runs inside that signature, so that
    strict mode names it at a launch the method builds."""

    def wrap(cls):
        init = cls.__init__
        entry = _declare(name, init, "instance", declared)
        site = (entry, Binder(init, skip_self=True))

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            if _compiling():
                return init(self, *args, **kwargs)
            local = _local
            if local.collecting is not None and local.call is None:
                # Made by a function :func:`warm_up` runs: its constructor's
                # arguments are the call, and nothing is made.
                local.collecting.append((site, args, kwargs))
                raise _Collected
            active = _ACTIVE
            if active is None:
                active = _activate()
            signature = _NOT_WARMED_UP
            if active:
                # (Also one made inside a warmed-up entry call: its methods
                # launch after that call, and no replay of that call makes it.)
                try:
                    signature = _settle_call(site, args, kwargs)
                except Exception as error:  # noqa: BLE001  it goes on without it
                    logger.warning(f"FlyDSL AOT warm-up of a {name} instance: {error}")
            if signature is _NOT_WARMED_UP:
                # Not warmed up: the entries it calls warm their own.
                return init(self, *args, **kwargs)
            # (Also one whose replay failed: strict mode holds its launches
            # to that, as it holds an entry call's.)
            self._flydsl_call_signature = signature
            outer = _local.call
            _local.call = _inside(signature)
            try:
                return init(self, *args, **kwargs)
            finally:
                _local.call = outer

        cls.__init__ = __init__

        def make(method):
            @functools.wraps(method)
            def call(self, *args, **kwargs):
                if _compiling():  # before the getattr: no guard on it
                    return method(self, *args, **kwargs)
                signature = getattr(self, "_flydsl_call_signature", None)
                if signature is None:
                    return method(self, *args, **kwargs)
                local = _local
                outer = local.call
                local.call = [outer, None, None, None, signature]
                try:
                    return method(self, *args, **kwargs)
                finally:
                    local.call = outer

            return call

        # (Every name a method is bound to in the class body: an alias, and
        # ``__call__``, launch as the method does.)
        for attr, value in list(vars(cls).items()):
            if inspect.isfunction(value) and (
                not attr.startswith("_") or attr == "__call__"
            ):
                setattr(cls, attr, make(value))
        cls.__wrapped_entry__ = name
        _wrapped[name] = cls
        _sites[name] = site
        return cls

    return wrap


def target_of(name: str):
    """What a replay of the entry ``name`` calls: the function
    :func:`replayed_entry` wrapped, not whatever the public name is bound
    to above it (a routed custom op, whose fake answers FakeTensors); an
    instance entry's class."""
    return _wrapped[name]
