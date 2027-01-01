# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Explicit test and benchmark hooks for aiter.moev2.

The legacy code is driven by assigning module globals (`kernel_bench_callable`,
`cfg_2stages` and `_fused_decode_sort_quant_disabled` in aiter.fused_moe,
`_moe_sorting_impl` in aiter.moev2.segments.sort, which legacy and v2 share). These
context managers replace that: they restore the previous state on exit, so a failing
test cannot leak its override into the next. Other legacy module globals (tuned tables,
legacy helpers) are read by the legacy code only: a test that assigns one runs its calls
in `legacy_only`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import contextlib
import contextvars
import os

from . import envs

_kernel_calls: list | None = None
_sort_impl = None
_fused_decode_sort_quant_off = False


@contextlib.contextmanager
def set_kernel_bench_callable(calls: list | None = None):
    """Collect `(stage name, zero-argument callable)` for every kernel v2 launches.

    Benchmarks re-run the callables to time each kernel alone. Yields the list.
    """
    global _kernel_calls
    previous, _kernel_calls = _kernel_calls, [] if calls is None else calls
    try:
        yield _kernel_calls
    finally:
        _kernel_calls = previous


def legacy_kernel_bench(calls: list | None):
    """`set_kernel_bench_callable(calls)`, or nothing when `calls` is None."""
    if calls is None:
        return contextlib.nullcontext()
    return set_kernel_bench_callable(calls)


_UNSET = contextlib.nullcontext()


def legacy_globals(kernel_calls: list | None, fused_decode_sort_quant_off: bool):
    """The legacy code wraps v2's routing (the call-cache key reads the switch) and
    runs in this with its `kernel_bench_callable` and `_fused_decode_sort_quant_disabled`
    globals, so code that sets them drives v2 too."""
    if kernel_calls is None and not fused_decode_sort_quant_off:
        return _UNSET
    return _legacy_globals(kernel_calls, fused_decode_sort_quant_off)


@contextlib.contextmanager
def _legacy_globals(kernel_calls, fused_decode_sort_quant_off):
    off = (
        disable_fused_decode_sort_quant()
        if fused_decode_sort_quant_off
        else contextlib.nullcontext()
    )
    with legacy_kernel_bench(kernel_calls), off:
        yield


@contextlib.contextmanager
def legacy_only():
    """Run the MoE calls in the block on the legacy code, as `AITER_MOEV2=off` does,
    then restore the previous selection, also on error. For tests of legacy internals,
    which a call v2 runs never reads. Process-wide, as the variable is."""
    previous = os.environ.get(envs.AITER_MOEV2)
    os.environ[envs.AITER_MOEV2] = "off"
    envs.reload()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(envs.AITER_MOEV2, None)
        else:
            os.environ[envs.AITER_MOEV2] = previous
        envs.reload()


_on_v2 = contextvars.ContextVar("aiter_moev2_on_v2", default=False)


def run_on_v2(fn, *args, **kwargs):
    """`fn(*args, **kwargs)` as part of a v2 call. Backends that legacy also calls (the
    whole-graph implementations, the gfx942 FlyDSL backend's stages) reach legacy entry
    points such as `aiter.fused_moe.moe_sorting`, which tell the two apart with
    `on_v2()`."""
    token = _on_v2.set(True)
    try:
        return fn(*args, **kwargs)
    finally:
        _on_v2.reset(token)


def on_v2() -> bool:
    """Whether the caller runs inside `run_on_v2`."""
    return _on_v2.get()


def record_kernel(stage: str, call):
    """Called by the executor after building each kernel launch."""
    if _kernel_calls is not None:
        _kernel_calls.append((stage, call))


@contextlib.contextmanager
def set_sort_impl(impl):
    """Replace the sorting backend v2 calls; `impl` takes the backend's arguments."""
    global _sort_impl
    previous, _sort_impl = _sort_impl, impl
    try:
        yield impl
    finally:
        _sort_impl = previous


def sort_impl(default):
    """The sorting backend to call: the override if one is set, else `default`."""
    return default if _sort_impl is None else _sort_impl


@contextlib.contextmanager
def disable_fused_decode_sort_quant(disabled: bool = True):
    """Run the generic sort and activation quant where a fused decode sort+quant
    kernel (MXFP4 per-1x32 or fp8 per-1x128) would run."""
    global _fused_decode_sort_quant_off
    previous, _fused_decode_sort_quant_off = _fused_decode_sort_quant_off, disabled
    try:
        yield
    finally:
        _fused_decode_sort_quant_off = previous


def fused_decode_sort_quant_disabled() -> bool:
    return _fused_decode_sort_quant_off
