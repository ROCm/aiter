# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import time
from functools import cache, partial
from unittest import mock

import pandas as pd
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import aiter
from aiter import dtypes
from aiter.jit.core import get_args_of_build
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import aiter_operator
from aiter.test_common import benchmark, checkAllclose, run_perftest

OPS = {
    "add": (aiter.add, torch.add),
    "sub": (aiter.sub, torch.sub),
    "mul": (aiter.mul, torch.mul),
    "div": (aiter.div, torch.div),
}

_BITS = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}


def make_input(shape, stride, dtype):
    # distinct values with both signs, plus +-0, +-inf and nan at the front. Magnitudes stay at or
    # above 1e-3, so results stay normal; test_subnormal_result covers subnormal ones.
    t = torch.empty_strided(shape, stride, dtype=dtype, device="cuda")
    src = torch.randn(shape, dtype=torch.float32, device="cuda") * 4
    src = torch.where(src < 0, src - 1e-3, src + 1e-3)
    flat = src.view(-1)
    specials = [0.0, -0.0, float("inf"), -float("inf"), float("nan")]
    n = min(len(specials), flat.numel())
    flat[:n] = torch.tensor(specials[:n], device="cuda")
    t.copy_(src)
    return t


def assert_bitwise(out, ref, msg):
    # bitwise equal to torch, sign of zero included; any nan matches any nan
    assert (
        out.shape == ref.shape and out.dtype == ref.dtype
    ), f"{msg}: got {out.dtype}{tuple(out.shape)}, torch {ref.dtype}{tuple(ref.shape)}"
    bits = _BITS[out.dtype]
    o = out.contiguous().view(bits)
    r = ref.contiguous().view(bits)
    same = (o == r) | (out.contiguous().isnan() & ref.contiguous().isnan())
    bad = int((~same).sum().item())
    assert bad == 0, f"{msg}: {bad} of {out.numel()} elements differ from torch"


def compare(out, ref, msg):
    nan_both = out.isnan() & ref.isnan()
    err = checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=0,
        atol=0,
        msg=msg,
        mask=~nan_both,
    )
    assert_bitwise(out, ref, msg)
    return err


def run_torch(op, input, other):
    return OPS[op][1](input, other)


@benchmark()
def test_binary(shape, stride, other_shape, other_stride, op, dtype):
    a = make_input(shape, stride, dtype)
    b = make_input(other_shape, other_stride, dtype)
    ref = run_torch(op, a, b)
    fn = OPS[op][0]
    out = fn(a, b)
    err = compare(out, ref, f"{op} {dtype} {shape} {other_shape}: ")
    _, us = run_perftest(fn, a, b, num_iters=20, num_rotate_args=1)
    nbytes = a.nbytes + b.nbytes + out.nbytes
    return {
        "gfx": get_gfx_runtime(),
        "aiter us": us,
        "aiter TB/s": nbytes / us / 1e6,
        "aiter err": err,
    }


INPLACE_OPS = {
    "add": aiter.add_,
    "sub": aiter.sub_,
    "mul": aiter.mul_,
    "div": aiter.div_,
}

# gfx archs on which aiter.add / sub / mul run the flat 16-byte-vector kernel
FLAT_GFX = ["gfx950", "gfx942"]


@cache
def keeps_denormals():
    # whether this build compiles the binary modules with -fno-gpu-flush-denormals-to-zero and
    # AITER_BINARY_KEEP_DENORMALS: module_aiter_operator in aiter/jit/optCompilerConfig.json asks
    # for both only when every arch the build targets (GPU_ARCHS, else the native one) is gfx942 or
    # gfx950. Every other build flushes fp32 denormals to zero, as the binary modules always did, and
    # runs no flat kernel: tensor pairs run as on main and host scalars in torch.
    flags = get_args_of_build("module_aiter_operator")["flags_extra_hip"]
    return "-fno-gpu-flush-denormals-to-zero" in flags


# output sizes around the flat kernel's limits: whole 16-byte vectors, and its switches of
# cache-policy bits (1 MiB on gfx942; on gfx950 1.5 MiB out of place, 8 MiB and 16.75 MiB in
# place). Each case runs as (1, n) and as 1-D (n,) operands; the general kernels take 1-D ones
# only for n a multiple of 128 elements.
SAME_SHAPE_CASES = {
    "16B": 16,
    "1MiB-16": (1 << 20) - 16,
    "1MiB": 1 << 20,
    "1MiB+16": (1 << 20) + 16,
    "1.5MiB-16": (3 << 19) - 16,
    "1.5MiB": 3 << 19,
    "2MiB": 2 << 20,
    "8MiB-16": (8 << 20) - 16,
    "8MiB": 8 << 20,
    "16.75MiB-16": (67 << 18) - 16,
    "16.75MiB": 67 << 18,
    "1MiB+2": (1 << 20) + 2,
    "misaligned": 1 << 20,
    "partial_block": None,
}


def same_shape_operands(case, dtype, rank):
    esize = torch.finfo(dtype).bits // 8
    if case == "partial_block":
        # not a whole number of 256-vector blocks for any of the three dtypes
        shape = (5, 7176)
        a, b = make_input(shape, (7176, 1), dtype), make_input(shape, (7176, 1), dtype)
    else:
        n = -(-SAME_SHAPE_CASES[case] // esize)
        b = make_input((1, n), (n, 1), dtype)
        if case == "misaligned":
            a = make_input((1, n + 1), (n + 1, 1), dtype)[:, 1:]
        else:
            a = make_input((1, n), (n, 1), dtype)
    if rank == 1:
        # views of the same memory, so the misaligned case keeps its offset
        a, b = a.view(-1), b.view(-1)
    return a, b


def flat_kernels_launched(fn, fresh=None, label="", pattern="operator_flat_kernel"):
    # fn's result and the flat kernels it launched. The profiler now and then records no device
    # kernel at all; then the call fresh() returns, the same op on new operands made outside the
    # profile, is profiled again after a short pause, up to 3 times, with a warning each time. A
    # profile with device kernels but not the expected one is taken as it is.
    call = fn
    for attempt in range(4):
        if attempt:
            aiter.logger.warning(
                "profile recorded no device kernel, re-profiling %s (attempt %d/4)",
                label,
                attempt + 1,
            )
            call = fresh()
            time.sleep(0.075)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            res = call()
            torch.cuda.synchronize()
        if attempt == 0:
            out = res
        events = prof.key_averages()
        names = [e.key for e in events if pattern in e.key]
        if fresh is None or any(e.device_type == DeviceType.CUDA for e in events):
            break
    return out, names


# the flat kernels' cache-policy bits (kFlat* in binary_operator.cuh)
PLAIN, NT, SC1, SC0NT = 0, 2, 16, 3


def flat_bits(gfx, nbytes, inplace):
    # operator_flat_kernel's (load, store) bits; must match binary_flat_launch()
    if gfx == "gfx942":
        return (NT, SC0NT) if nbytes >= 1 << 20 else (PLAIN, SC1)
    if inplace:
        return (PLAIN, SC0NT) if 8 << 20 <= nbytes < 67 << 18 else (PLAIN, SC1)
    return (PLAIN, SC0NT) if nbytes >= 3 << 19 else (PLAIN, SC1)


def flat_scalar_bits(gfx, nbytes, inplace):
    # operator_flat_scalar_kernel's (load, store) bits; must match binary_scalar_process()
    if gfx == "gfx942":
        return (NT, SC0NT) if nbytes >= (5 << 18 if inplace else 5 << 19) else (NT, SC1)
    return (PLAIN, PLAIN) if inplace and 4 << 20 <= nbytes < 48 << 20 else (PLAIN, SC1)


def assert_flat_variant(names, kernel, bits, msg):
    # exactly one flat kernel ran, with the expected cache-policy bits as its last two template
    # arguments; the profiler may report the name demangled (", 0, 16>") or mangled ("Li0ELi16E")
    load, store = bits
    forms = (f", {load}, {store}>", f"Li{load}ELi{store}E")
    assert len(names) == 1 and any(
        t in names[0] for t in forms
    ), f"{msg}expected {kernel}<..., {load}, {store}>, got {names}"


@benchmark()
def test_same_shape(case, op, dtype, inplace, rank):
    a, b = same_shape_operands(case, dtype, rank)
    nbytes = a.numel() * a.element_size()
    gfx = get_gfx_runtime()
    eligible = (
        gfx in FLAT_GFX
        and keeps_denormals()
        and op != "div"
        and nbytes % 16 == 0
        and a.data_ptr() % 16 == 0
    )
    ref = run_torch(op, a.clone(), b)
    fn = INPLACE_OPS[op] if inplace else OPS[op][0]
    # every case launches a kernel; new operands of the same case keep its layout and alignment
    label = f"{op}{'_' if inplace else ''} {dtype} {case} {tuple(a.shape)}"
    out, names = flat_kernels_launched(
        lambda: fn(a, b),
        lambda: partial(fn, *same_shape_operands(case, dtype, rank)),
        label,
    )
    if inplace:
        assert out is a, f"{op}_ must return its input"
    msg = f"{label}: "
    err = compare(out, ref, msg)

    if eligible:
        assert_flat_variant(
            names, "operator_flat_kernel", flat_bits(gfx, nbytes, inplace), msg
        )
    else:
        assert not names, f"{msg}unexpected flat kernel {names}"

    _, us = run_perftest(fn, a, b, num_iters=20, num_rotate_args=1)
    return {
        "gfx": gfx,
        "flat": bool(names),
        "aiter us": us,
        "aiter TB/s": 3 * nbytes / us / 1e6,
        "aiter err": err,
    }


HOST_SCALAR_SHAPES = [(256, 7168), (3, 5), (1, 1), (0,)]
# bf16 1-D outputs on both sides of each arch's switches of the scalar kernel's cache-policy bits
# (flat_scalar_bits): (shape, inplace) for mul by 0.5
SCALAR_BITS_CASES = [
    ((((5 << 18) - 16) // 2,), True),
    (((5 << 18) // 2,), True),
    ((((5 << 19) - 16) // 2,), False),
    (((5 << 19) // 2,), False),
    ((((4 << 20) - 16) // 2,), True),
    (((4 << 20) // 2,), True),
    (((4 << 20) // 2,), False),
    ((((48 << 20) - 16) // 2,), True),
    (((48 << 20) // 2,), True),
]
HOST_SCALARS = [
    0.5,
    3,
    -2.5,
    1,
    0.0,
    -0.0,
    float("inf"),
    -float("inf"),
    float("nan"),
    1e-30,
    1e-39,
    1e-40,
    -1e-40,
    1e39,
    3.4028235e38,
    2**53,
    2**53 + 2**29 + 1,
    2**54 + 2**30 + 1,
    2**64 + 1,
    True,
]


def run_torch_scalar(op, inplace, x, s):
    # the torch result, or the exception torch raises
    try:
        if inplace:
            return getattr(x, f"{op}_")(s), None
        return OPS[op][1](x, s), None
    except Exception as e:  # noqa: BLE001
        return None, e


@benchmark()
def test_host_scalar(shape, scalar, op, dtype, inplace):
    stride = tuple(int(torch.Size(shape[i + 1 :]).numel()) for i in range(len(shape)))
    x = make_input(shape, stride, dtype)
    x_bits = x.clone()
    ref, ref_err = run_torch_scalar(op, inplace, x.clone(), scalar)
    fn = INPLACE_OPS[op] if inplace else OPS[op][0]
    label = f"{op}{'_' if inplace else ''} {dtype} {shape} {scalar!r}"
    msg = f"{label}: "

    if ref_err is not None:
        try:
            fn(x, scalar)
        except type(ref_err):
            return {"gfx": get_gfx_runtime(), "flat": False, "torch error": True}
        raise AssertionError(f"{msg}torch raises {ref_err!r}, aiter does not")

    gfx = get_gfx_runtime()
    nbytes = x.numel() * x.element_size()
    # a build that flushes denormals takes no host scalar; fp16 host scalars, and ints that aren't
    # exact as doubles, run in torch
    expect_flat = (
        gfx in FLAT_GFX
        and keeps_denormals()
        and dtype != dtypes.fp16
        and not isinstance(scalar, bool)
        and not (isinstance(scalar, int) and abs(scalar) > 2**53)
        and 0 < nbytes
        and nbytes % 16 == 0
    )
    # every case that launches a kernel (flat or torch's) re-profiles; [0] launches nothing
    fresh = (lambda: partial(fn, x_bits.clone(), scalar)) if nbytes > 0 else None
    out, names = flat_kernels_launched(
        lambda: fn(x, scalar), fresh, label, pattern="operator_flat_scalar_kernel"
    )
    err = compare(out, ref, msg)

    if inplace:
        assert out is x, f"{msg}must return its input"
    else:
        assert out is not x, f"{msg}returns its input"
        assert x.numel() == 0 or out.data_ptr() != x.data_ptr(), f"{msg}aliases input"
        assert_bitwise(x, x_bits, f"{msg}input changed")

    assert (
        bool(names) == expect_flat
    ), f"{msg}expected flat scalar kernel: {expect_flat}, launched {names}"
    if names:
        assert_flat_variant(
            names,
            "operator_flat_scalar_kernel",
            flat_scalar_bits(gfx, nbytes, inplace),
            msg,
        )

    ret = {
        "gfx": gfx,
        "flat": bool(names),
        "torch error": False,
        "aiter err": err,
    }
    if shape == HOST_SCALAR_SHAPES[0] and scalar == 0.5:
        _, us = run_perftest(fn, x, scalar, num_iters=20, num_rotate_args=1)
        ret["aiter us"] = us
        ret["aiter TB/s"] = 2 * nbytes / us / 1e6
    return ret


def test_stale_scalar_module(dtype):
    """The JIT loads a cached binary module as it is, so one built before binary_host_scalar existed
    has no such binding. A host-scalar call then returns torch's result instead of raising, warns
    once, and does not try that module's binding again."""
    name = str(dtype).split(".")[1]

    def no_binding(*_args, **_kwargs):
        raise AttributeError(
            f"module 'module_aiter_mul_{name}_{name}' has no attribute 'binary_host_scalar'"
        )

    shape = HOST_SCALAR_SHAPES[0]
    x = make_input(shape, (shape[1], 1), dtype)
    calls = [
        (aiter.mul, torch.mul, 0.5),
        (aiter.mul, torch.mul, -2.5),
        (aiter.div, torch.div, 3),
        (aiter.mul_, torch.mul, 0.5),
    ]
    missing = aiter_operator._scalar_to_torch
    saved = set(missing)
    # earlier calls may have filled it: a build that flushes denormals answers BUILD_FLUSHES
    missing.clear()
    try:
        with mock.patch.object(
            aiter_operator, "_binary_scalar_kernel", side_effect=no_binding
        ) as kernel, mock.patch.object(aiter.logger, "warning") as warning:
            outs = [fn(x.clone(), s) for fn, _, s in calls]
    finally:
        missing.clear()
        missing.update(saved)
    for out, (fn, torch_fn, s) in zip(outs, calls):
        assert_bitwise(
            out, torch_fn(x, s), f"stale module, {fn.__name__} {dtype} {s!r}"
        )
    # mul and div by a scalar share the mul module, which is tried once; other archs and fp16, which
    # runs in torch, never try it
    tried = int(get_gfx_runtime() in FLAT_GFX and dtype != dtypes.fp16)
    assert (
        kernel.call_count == tried and warning.call_count == tried
    ), f"stale module {dtype}: {kernel.call_count} binding calls, {warning.call_count} warnings"


def test_scalar_build_flushes(dtype):
    """A module built without -fno-gpu-flush-denormals-to-zero answers BINARY_SCALAR_BUILD_FLUSHES:
    no host scalar of its op and dtype applies, so the wrappers remember that and stop calling the
    binding. BINARY_SCALAR_DECLINED holds for one call only, and the next call asks the
    binding again."""
    if get_gfx_runtime() not in FLAT_GFX or dtype == dtypes.fp16:
        return  # the binding is never called there
    shape = HOST_SCALAR_SHAPES[0]
    x = make_input(shape, (shape[1], 1), dtype)
    memo = aiter_operator._scalar_to_torch
    saved = set(memo)
    try:
        for answer, calls in (
            (aiter_operator._BINARY_SCALAR_BUILD_FLUSHES, 1),
            (aiter_operator._BINARY_SCALAR_DECLINED, 3),
        ):
            memo.clear()
            with mock.patch.object(
                aiter_operator, "_binary_scalar_kernel", return_value=answer
            ) as kernel:
                outs = [aiter.mul(x, 0.5) for _ in range(3)]
            for out in outs:
                assert_bitwise(
                    out, torch.mul(x, 0.5), f"binding answer {answer}, mul {dtype}"
                )
            assert (
                kernel.call_count == calls
            ), f"binding answer {answer}, {dtype}: {kernel.call_count} binding calls, expected {calls}"
    finally:
        memo.clear()
        memo.update(saved)


def assert_raises_like_torch(fn, torch_fn, args, msg):
    # fn(*args) must raise what torch_fn(*args) raises
    try:
        torch_fn(*args)
    except Exception as e:  # noqa: BLE001
        ref_err = e
    else:
        raise AssertionError(f"{msg}: torch accepts it, so the case tests nothing")
    try:
        fn(*args)
    except type(ref_err):
        return
    raise AssertionError(f"{msg}: torch raises {ref_err!r}, aiter does not")


def test_rank_over_limit(dtype):
    """aiter_tensor_t holds at most 8 dimensions, and the binding's tensor conversion asserts on
    more. A host-scalar call on such a tensor returns torch's result."""
    shape = (1,) * 8 + (8,)
    stride = tuple(int(torch.Size(shape[i + 1 :]).numel()) for i in range(len(shape)))
    x = make_input(shape, stride, dtype)
    for op, scalar in (("mul", 0.5), ("add", 1.5), ("sub", 1.5), ("div", 3)):
        msg = f"9 dimensions, {op} {dtype} {scalar!r}"
        ref = OPS[op][1](x, scalar)
        assert_bitwise(OPS[op][0](x, scalar), ref, msg)
        y = x.clone()
        assert INPLACE_OPS[op](y, scalar) is y, f"{msg}: {op}_ must return its input"
        assert_bitwise(y, ref, f"{msg}, in place")


def test_cpu_other(dtype):
    """A CPU tensor other goes to torch whatever its dtype, before a module is built for it: torch
    takes a 0-dim one with a GPU tensor, and refuses any other."""
    x = make_input((3, 5), (5, 1), dtype)
    x_bits = x.clone()
    for other_dtype in (torch.float64, torch.float32, dtype):
        scalar = torch.tensor(0.5, dtype=other_dtype)
        for op in OPS:
            msg = f"0-dim CPU {other_dtype} other, {op} {dtype}"
            ref = OPS[op][1](x, scalar)
            assert_bitwise(OPS[op][0](x, scalar), ref, msg)
            y = x.clone()
            assert (
                INPLACE_OPS[op](y, scalar) is y
            ), f"{msg}: {op}_ must return its input"
            assert_bitwise(y, ref, f"{msg}, in place")
    row = torch.ones(5, dtype=dtype)
    for op in OPS:
        msg = f"1-D CPU other, {op} {dtype}"
        assert_raises_like_torch(OPS[op][0], OPS[op][1], (x, row), msg)
        assert_raises_like_torch(
            INPLACE_OPS[op],
            getattr(torch.Tensor, f"{op}_"),
            (x, row),
            f"{msg}, in place",
        )
    assert_bitwise(x, x_bits, f"CPU other, {dtype}: input changed")


def test_other_gpu(dtype):
    """Operands on two GPUs: torch refuses them, and no kernel may run on one GPU with a pointer
    into the other. (8,) is a pair only the flat kernel takes, and (256, 7168) one the contiguous
    pattern takes. Needs two visible GPUs."""
    if torch.cuda.device_count() < 2:
        return
    there = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
    for shape, stride in (((8,), (1,)), ((256, 7168), (7168, 1))):
        a = make_input(shape, stride, dtype)
        b = make_input(shape, stride, dtype).to(f"cuda:{there}")
        a_bits, b_bits = a.clone(), b.clone()
        for op in OPS:
            msg = f"other on cuda:{there}, {op} {dtype} {shape}"
            assert_raises_like_torch(OPS[op][0], OPS[op][1], (a, b), msg)
            assert_raises_like_torch(
                INPLACE_OPS[op],
                getattr(torch.Tensor, f"{op}_"),
                (a, b),
                f"{msg}, in place",
            )
        assert_bitwise(
            a, a_bits, f"other on cuda:{there}, {dtype} {shape}: input changed"
        )
        assert_bitwise(
            b, b_bits, f"other on cuda:{there}, {dtype} {shape}: other changed"
        )


def test_input_on_other_device(dtype):
    """Operands on a GPU other than the current one: compile_ops installs the current device's
    stream, so no flat kernel may launch for them, whether a side stream is current there or on
    the operands' GPU. Host scalars and the 1-D lengths that main sends to torch then run in torch.
    With the operands' own GPU current the flat kernels run. Main's own shapes are left out: main's
    kernels launch there as on main. Needs two visible GPUs."""
    if torch.cuda.device_count() < 2:
        return
    here = torch.cuda.current_device()
    there = (here + 1) % torch.cuda.device_count()
    esize = torch.finfo(dtype).bits // 8
    flat_build = get_gfx_runtime() in FLAT_GFX and keeps_denormals()
    shape = HOST_SCALAR_SHAPES[0]
    with torch.cuda.device(there):
        # one 16-byte vector, and whole 16-byte vectors that aren't whole 128-element rows
        pairs = [
            (make_input((n,), (1,), dtype), make_input((n,), (1,), dtype))
            for n in (16 // esize, 32784 // esize)
        ]
        x = make_input(shape, (shape[1], 1), dtype)
    torch.cuda.synchronize(there)

    def profiled(call):
        # call() inside the profile, with a wait for the operands' GPU
        def run():
            out = call()
            torch.cuda.synchronize(there)
            return out

        return run

    def check(call, ref, expect, label, pattern):
        out, names = flat_kernels_launched(
            profiled(call), lambda: profiled(call), label, pattern=pattern
        )
        assert (
            bool(names) == expect
        ), f"{label}: expected flat: {expect}, launched {names}"
        assert_bitwise(out, ref, label)

    def on_copy(fn, t, other):
        # fn on a copy of t, so that every call and every re-profile starts from the same operands
        return fn(t.clone(), other)

    def check_all(where, flat):
        for a, b in pairs:
            for op in ("add", "sub", "mul"):
                label = f"{op} {dtype} ({a.numel()},) {where}"
                check(
                    partial(OPS[op][0], a, b),
                    OPS[op][1](a, b),
                    flat,
                    label,
                    "operator_flat_kernel",
                )
                check(
                    partial(on_copy, INPLACE_OPS[op], a, b),
                    getattr(torch.Tensor, f"{op}_")(a.clone(), b),
                    flat,
                    f"{label}, in place",
                    "operator_flat_kernel",
                )
        for op in OPS:
            label = f"{op} {dtype} {shape} * 0.5 {where}"
            check(
                partial(OPS[op][0], x, 0.5),
                OPS[op][1](x, 0.5),
                flat and dtype != dtypes.fp16,
                label,
                "operator_flat_scalar_kernel",
            )
            check(
                partial(on_copy, INPLACE_OPS[op], x, 0.5),
                getattr(torch.Tensor, f"{op}_")(x.clone(), 0.5),
                flat and dtype != dtypes.fp16,
                f"{label}, in place",
                "operator_flat_scalar_kernel",
            )

    # Binary modules built without the current-device check would launch below with the current
    # device's side stream. With no side stream such a launch is harmless (it runs on the operands'
    # GPU), so this probe stops the test on such modules before the cases that could do harm. Each
    # op and dtype has its own module, and a host scalar runs in its op's module (div in mul's), so
    # the pair's add, sub and mul reach every module the cases call.
    name = str(dtype).split(".")[1]
    with torch.cuda.device(here):
        for op in ("add", "sub", "mul"):
            call = partial(OPS[op][0], *pairs[0])
            _, names = flat_kernels_launched(
                profiled(call), partial(profiled, call), f"probe {op} {dtype}"
            )
            assert not names, (
                f"{op} {dtype}: a flat kernel ran for operands on cuda:{there} with cuda:{here} "
                f"current: module_aiter_{op}_{name}_{name} predates the current-device check; "
                "rebuild it"
            )
    side_here = torch.cuda.Stream(device=here)
    side_there = torch.cuda.Stream(device=there)
    with torch.cuda.device(here), torch.cuda.stream(side_here):
        check_all(f"on cuda:{there}, cuda:{here} current with a side stream", False)
    with torch.cuda.stream(side_there), torch.cuda.device(here):
        check_all(f"on cuda:{there} with a side stream, cuda:{here} current", False)
    with torch.cuda.device(there), torch.cuda.stream(side_there):
        check_all(f"on cuda:{there}, current with a side stream", flat_build)
    side_here.synchronize()
    side_there.synchronize()


def test_partial_overlap(dtype):
    """An in-place output that overlaps the other operand without being it: a flat kernel's
    threads would read what other threads have written. torch refuses such a pair, and so must
    aiter for a pair that only the flat kernel takes; an output that is the other operand itself
    stays supported."""
    esize = torch.finfo(dtype).bits // 8
    shift = 16 // esize  # one 16-byte vector
    n = 32784 // esize  # whole 16-byte vectors, but not whole 128-element rows
    for op in ("add", "sub", "mul"):
        buf = make_input((n + shift,), (1,), dtype)
        buf_bits = buf.clone()
        msg = f"{op}_ {dtype} ({n},) on an other shifted by {shift} elements"
        assert_raises_like_torch(
            INPLACE_OPS[op],
            getattr(torch.Tensor, f"{op}_"),
            (buf[:-shift], buf[shift:]),
            msg,
        )
        assert_bitwise(buf, buf_bits, f"{msg}: operands changed")

        x = make_input((n,), (1,), dtype)
        ref = OPS[op][1](x.clone(), x.clone())
        assert INPLACE_OPS[op](x, x) is x, f"{op}_ must return its input"
        assert_bitwise(x, ref, f"{op}_ {dtype} ({n},) on itself")


# tensor (op) tensor cases and the kernel families b5b4bf9's dispatch picks for them: contiguous
# (operator_element_kernel or operator_contiguous_kernel_naive; for mul on gfx950 and gfx942 the
# flat kernel), odd-sized contiguous (operator_contiguous_big_tile_kernel, never flat), broadcast
# (operator_bcast_tile_kernel, operator_bcast_scalar_unroll_vectorize_naive) and the transpose tile
# kernel (operator_tn_big_tile_kernel: same 3-D shape, b non-contiguous with stride(1) == 1)
SUBNORMAL_CASES = [
    ((64, 7168), (64, 7168), "contiguous"),
    ((256, 8192), (256, 8192), "contiguous"),
    ((1001, 1003), (1001, 1003), "contiguous"),  # odd-sized contiguous
    ((64, 96, 576), (1, 96, 576), "contiguous"),
    ((256, 96, 576), (1,), "contiguous"),
    ((16, 512, 576), (16, 512, 576), "transposed"),
]


def subnormal_operands(shape, other_shape, layout, op, dtype):
    # a normal numerator, and an operand that puts every result below the dtype's smallest normal;
    # layout "transposed" makes b a transpose(1, 2) view of a contiguous tensor
    e, k = (10, 10) if dtype == dtypes.fp16 else (100, 30)
    sign = torch.randint(0, 2, shape, device="cuda") * 2 - 1
    a = (sign * (1 + torch.rand(shape, device="cuda")) * 2.0**-e).to(dtype)
    b_shape = other_shape
    if layout == "transposed":
        b_shape = (other_shape[0], other_shape[2], other_shape[1])
    b = (1 + torch.rand(b_shape, device="cuda")) * 2.0 ** (k if op == "div" else -k)
    b = b.to(dtype)
    return a, b.transpose(1, 2) if layout == "transposed" else b


def self_inplace(fn, t):
    # fn(t, t): the output is both operands
    return fn(t, t)


def self_inplace_call(fn, n, dtype):
    return partial(self_inplace, fn, make_input((n,), (1,), dtype))


def test_inplace_self(dtype):
    """x op= x, the output being both operands, 16 B below and at each edge of gfx950's in-place
    band from 8 MiB up to 16.75 MiB. Results against torch's own x.op_(x)."""
    esize = torch.finfo(dtype).bits // 8
    gfx = get_gfx_runtime()
    flat = gfx in FLAT_GFX and keeps_denormals()
    for op in ("add", "sub", "mul"):
        fn = INPLACE_OPS[op]
        for nbytes in ((8 << 20) - 16, 8 << 20, (67 << 18) - 16, 67 << 18):
            n = nbytes // esize
            x = make_input((n,), (1,), dtype)
            ref = x.clone()
            getattr(ref, f"{op}_")(ref)
            label = f"{op}_ {dtype} ({n},) on itself"
            out, names = flat_kernels_launched(
                partial(self_inplace, fn, x),
                partial(self_inplace_call, fn, n, dtype),
                label,
            )
            msg = f"{label}: "
            assert out is x, f"{msg}{op}_ must return its input"
            compare(out, ref, msg)
            if flat:
                assert_flat_variant(
                    names, "operator_flat_kernel", flat_bits(gfx, nbytes, True), msg
                )
            else:
                assert not names, f"{msg}unexpected flat kernel {names}"


def contiguous_input(shape, dtype):
    stride = tuple(int(torch.Size(shape[i + 1 :]).numel()) for i in range(len(shape)))
    return make_input(shape, stride, dtype)


def signs(shape, dtype):
    # +1 or -1 per element: a product with it is exact in every dtype and every build
    return torch.where(torch.randn(shape, device="cuda") > 0, 1.0, -1.0).to(dtype)


def fresh_call(fn, make, other):
    # fn on a new operand make() and other, for flat_kernels_launched's re-profiles
    return partial(fn, make(), other)


def exp_then_backward(fn, a, other):
    # a.exp() saves its result b for backward; b changed in place through a detached alias
    b = a.exp()
    fn(b.detach(), other)
    b.sum().backward()


def test_requires_grad(dtype):
    """aiter's kernels record no autograd history, so a call with an operand that requires grad
    runs in torch while grad mode is on: its result has torch's history and gradients, and an
    in-place change of a leaf that requires grad raises as in torch. Under torch.no_grad() and
    torch.inference_mode() the kernels run. An in-place call that a kernel took advances the
    input's version counter, as torch's own in-place ops do."""
    gfx = get_gfx_runtime()
    flat = gfx in FLAT_GFX and keeps_denormals()
    flat_scalar = flat and dtype != dtypes.fp16
    big = HOST_SCALAR_SHAPES[0]

    def leaf(shape):
        return contiguous_input(shape, dtype).requires_grad_()

    # grad on, out of place: torch's history and gradients, for a host scalar and for either
    # operand of a pair. A (8,) pair only the flat kernel takes; 1024 elements are whole
    # 128-element rows, which main's patterns take as well
    for op, s in (("add", 1.5), ("sub", 1.5), ("mul", 0.5), ("div", 3)):
        for shape in ((8,), big):
            x = leaf(shape)
            xr = x.detach().clone().requires_grad_()
            msg = f"{op} {dtype} {shape} {s!r} on a leaf that requires grad"
            out, ref = OPS[op][0](x, s), OPS[op][1](xr, s)
            assert out.grad_fn is not None, f"{msg}: no grad_fn"
            assert_bitwise(out.detach(), ref.detach(), msg)
            out.sum().backward()
            ref.sum().backward()
            assert_bitwise(x.grad, xr.grad, f"{msg}: gradient")
    for op in OPS:
        for n, side in itertools.product((8, 1024), (0, 1)):
            pair = [contiguous_input((n,), dtype) for _ in range(2)]
            pair[side].requires_grad_()
            refs = [t.detach().clone().requires_grad_(t.requires_grad) for t in pair]
            msg = f"{op} {dtype} ({n},) pair, operand {side} requires grad"
            out, ref = OPS[op][0](*pair), OPS[op][1](*refs)
            assert out.grad_fn is not None, f"{msg}: no grad_fn"
            assert_bitwise(out.detach(), ref.detach(), msg)
            out.sum().backward()
            ref.sum().backward()
            assert_bitwise(pair[side].grad, refs[side].grad, f"{msg}: gradient")

    # no_grad and inference_mode: the kernels run for operands that require grad, an nn.Parameter
    # among them, with torch's values and no history. In place, the leaf's version advances and it
    # stays a leaf that requires grad, as with torch. Operands are made outside the mode, so none is
    # an inference tensor
    for mode in (torch.no_grad, torch.inference_mode):
        how = f"under torch.{mode.__name__}()"
        p = torch.nn.Parameter(contiguous_input((8,), dtype))
        for fn, other, make, pattern, expect in (
            (
                aiter.mul,
                0.5,
                partial(leaf, big),
                "operator_flat_scalar_kernel",
                flat_scalar,
            ),
            (
                aiter.mul,
                p,
                partial(contiguous_input, (8,), dtype),
                "operator_flat_kernel",
                flat,
            ),
            (
                aiter.mul_,
                0.5,
                partial(leaf, big),
                "operator_flat_scalar_kernel",
                flat_scalar,
            ),
            (aiter.add_, p, partial(leaf, (8,)), "operator_flat_kernel", flat),
        ):
            # the first operand and three for re-profiles
            operands = [make() for _ in range(4)]
            t = operands.pop()
            plain = other.detach() if isinstance(other, torch.Tensor) else other
            ref = getattr(torch, fn.__name__.rstrip("_"))(t.detach(), plain)
            version = t._version
            what = "a Parameter" if isinstance(other, torch.Tensor) else repr(other)
            label = f"{fn.__name__} {dtype} {tuple(t.shape)} {what} {how}"
            msg = f"{label}: "
            with mode():
                out, names = flat_kernels_launched(
                    partial(fn, t, other),
                    partial(fresh_call, fn, operands.pop, other),
                    label,
                    pattern,
                )
                assert (
                    bool(names) == expect
                ), f"{msg}expected {pattern}: {expect}, launched {names}"
                assert out.grad_fn is None, f"{msg}has a grad_fn"
                assert_bitwise(out, ref, label)
            if fn.__name__.endswith("_"):
                assert out is t, f"{msg}{fn.__name__} must return its input"
                assert t._version > version, f"{msg}the version did not advance"
                assert (
                    t.is_leaf and t.requires_grad
                ), f"{msg}no longer a leaf that requires grad"

    # grad on, in place on a leaf that requires grad: torch raises, and so must aiter
    y = contiguous_input((8,), dtype)
    for fn, other in (
        (aiter.add_, 1.5),
        (aiter.sub_, 1.5),
        (aiter.mul_, 0.5),
        (aiter.mul_, 1),
        (aiter.div_, 3),
        (aiter.add_, y),
        (aiter.sub_, y),
        (aiter.mul_, y),
        (aiter.div_, y),
    ):
        what = "a pair" if isinstance(other, torch.Tensor) else repr(other)
        assert_raises_like_torch(
            fn,
            getattr(torch.Tensor, fn.__name__),
            (leaf((8,)), other),
            f"{fn.__name__} {dtype} (8,) {what} on a leaf that requires grad",
        )
    # grad on, in place on a tensor computed from a leaf: torch's gradients
    for other in (0.5, y):
        a = leaf((8,))
        ar = a.detach().clone().requires_grad_()
        b, br = a * 2, ar * 2
        what = "a pair" if isinstance(other, torch.Tensor) else repr(other)
        msg = f"mul_ {dtype} (8,) {what} on a tensor computed from a leaf"
        assert aiter.mul_(b, other) is b, f"{msg}: mul_ must return its input"
        br.mul_(other)
        b.sum().backward()
        br.sum().backward()
        assert_bitwise(a.grad, ar.grad, f"{msg}: gradient")
    # an expanded tensor: its elements share memory, so torch refuses to write it in place; it isn't
    # contiguous, so it reaches torch
    t = torch.zeros(1, device="cuda", dtype=dtype).expand(16)
    for s in (1, 0.5):
        assert_raises_like_torch(
            aiter.mul_, torch.Tensor.mul_, (t, s), f"mul_ {dtype} expanded (16,) {s!r}"
        )

    # the version advances wherever an in-place call ran: in the flat scalar kernel, for every op and
    # for mul_ by 1, in the flat kernel, which has no div, and in main's patterns, which take
    # (1001, 1003), no whole number of 16-byte vectors
    for fn, shape, other, pattern, expect in (
        (aiter.add_, big, 1.5, "operator_flat_scalar_kernel", flat_scalar),
        (aiter.sub_, big, 1.5, "operator_flat_scalar_kernel", flat_scalar),
        (aiter.mul_, big, 0.5, "operator_flat_scalar_kernel", flat_scalar),
        (aiter.mul_, big, 1, "operator_flat_scalar_kernel", flat_scalar),
        (aiter.div_, big, 3, "operator_flat_scalar_kernel", flat_scalar),
        (aiter.add_, (8,), None, "operator_flat_kernel", flat),
        (aiter.sub_, (8,), None, "operator_flat_kernel", flat),
        (aiter.mul_, (1001, 1003), None, "operator_", True),
        (aiter.div_, (1001, 1003), None, "operator_", True),
    ):
        make = partial(contiguous_input, shape, dtype)
        x = make()
        o = signs(shape, dtype) if other is None else other
        ref = getattr(torch.Tensor, fn.__name__)(x.clone(), o)
        version = x._version
        what = "a pair" if other is None else repr(other)
        label = f"{fn.__name__} {dtype} {shape} {what}"
        out, names = flat_kernels_launched(
            partial(fn, x, o), partial(fresh_call, fn, make, o), label, pattern
        )
        msg = f"{label}: "
        assert out is x, f"{msg}{fn.__name__} must return its input"
        assert (
            bool(names) == expect
        ), f"{msg}expected {pattern}: {expect}, launched {names}"
        assert x._version > version, f"{msg}the version did not advance"
        assert_bitwise(x, ref, label)

    # a tensor saved for backward and changed through a detached alias: backward raises, as in
    # torch, whether the change ran in aiter's kernel or in torch
    for other in (0.5, signs((8,), dtype)):
        what = "a pair" if isinstance(other, torch.Tensor) else repr(other)
        assert_raises_like_torch(
            partial(exp_then_backward, aiter.mul_),
            partial(exp_then_backward, torch.Tensor.mul_),
            (leaf((8,)), other),
            f"mul_ {dtype} (8,) {what} on a detached alias of a saved tensor",
        )

    # under torch.func.vmap a host-scalar call runs in torch: a batched tensor has no storage
    x = contiguous_input((4, 8), dtype)
    out = torch.func.vmap(lambda t: aiter.mul(t, 0.5))(x)
    assert_bitwise(out, torch.mul(x, 0.5), f"mul {dtype} (4, 8) 0.5 under vmap")


@benchmark()
def test_subnormal_result(shape, other_shape, layout, op, dtype, inplace):
    # the binary modules keep subnormal inputs and results, as torch does; every case must run an
    # aiter kernel (all named operator_*), or it would only compare torch with itself
    a, b = subnormal_operands(shape, other_shape, layout, op, dtype)
    ref = run_torch(op, a.clone(), b)
    label = f"{op}{'_' if inplace else ''} {dtype} {shape} {other_shape} {layout}"
    msg = f"{label}: "
    subnormal = (ref != 0) & (ref.abs() < torch.finfo(dtype).tiny)
    assert bool(subnormal.all()), f"{msg}not every torch result is subnormal"
    fn = INPLACE_OPS[op] if inplace else OPS[op][0]
    out, names = flat_kernels_launched(
        lambda: fn(a, b),
        lambda: partial(fn, *subnormal_operands(shape, other_shape, layout, op, dtype)),
        label,
        pattern="operator_",
    )
    assert names, f"{msg}no aiter kernel ran"
    if inplace:
        assert out is a, f"{msg}must return its input"
    err = compare(out, ref, msg)
    _, us = run_perftest(fn, a.clone(), b, num_iters=10, num_rotate_args=1)
    nbytes = 2 * a.nbytes + b.nbytes
    return {
        "gfx": get_gfx_runtime(),
        "kernel": names[0].split("(")[0],
        "aiter us": us,
        "aiter TB/s": nbytes / us / 1e6,
        "aiter err": err,
    }


def test_subnormal_scalar_result(op, dtype, inplace):
    """A normal host scalar that puts every result below the dtype's smallest normal: every build
    gives torch's subnormal results. One that keeps denormals runs the flat scalar kernel (bf16 and
    fp32); one that flushes them runs torch, as fp16 does in every build."""
    shape = SUBNORMAL_CASES[0][0]
    k = 10 if dtype == dtypes.fp16 else 30
    scalar = 2.0 ** (k if op == "div" else -k)
    a, _ = subnormal_operands(shape, shape, "contiguous", op, dtype)
    ref = OPS[op][1](a.clone(), scalar)
    label = f"{op}{'_' if inplace else ''} {dtype} {shape} {scalar!r}"
    msg = f"{label}: "
    subnormal = (ref != 0) & (ref.abs() < torch.finfo(dtype).tiny)
    assert bool(subnormal.all()), f"{msg}not every torch result is subnormal"
    fn = INPLACE_OPS[op] if inplace else OPS[op][0]
    out, names = flat_kernels_launched(
        lambda: fn(a, scalar),
        lambda: partial(
            fn, subnormal_operands(shape, shape, "contiguous", op, dtype)[0], scalar
        ),
        label,
        pattern="operator_flat_scalar_kernel",
    )
    expect_flat = (
        get_gfx_runtime() in FLAT_GFX and keeps_denormals() and dtype != dtypes.fp16
    )
    assert (
        bool(names) == expect_flat
    ), f"{msg}expected flat scalar kernel: {expect_flat}, launched {names}"
    if inplace:
        assert out is a, f"{msg}must return its input"
    compare(out, ref, msg)


def test_subnormal_tail_result(op, dtype, inplace):
    """Subnormal results of a 1-D pair whose length is whole 16-byte vectors but not whole
    128-element rows: no pattern takes it, so main runs torch. Every build must give torch's bits:
    one that keeps denormals runs mul in the flat kernel (div has none), one that flushes them runs
    torch as main does."""
    n = 32784 // (torch.finfo(dtype).bits // 8)
    a, b = subnormal_operands((n,), (n,), "contiguous", op, dtype)
    ref = run_torch(op, a.clone(), b)
    label = f"{op}{'_' if inplace else ''} {dtype} ({n},)"
    msg = f"{label}: "
    subnormal = (ref != 0) & (ref.abs() < torch.finfo(dtype).tiny)
    assert bool(subnormal.all()), f"{msg}not every torch result is subnormal"
    fn = INPLACE_OPS[op] if inplace else OPS[op][0]
    out, names = flat_kernels_launched(
        lambda: fn(a, b),
        lambda: partial(fn, *subnormal_operands((n,), (n,), "contiguous", op, dtype)),
        label,
    )
    expect_flat = get_gfx_runtime() in FLAT_GFX and keeps_denormals() and op != "div"
    assert (
        bool(names) == expect_flat
    ), f"{msg}expected flat kernel: {expect_flat}, launched {names}"
    if inplace:
        assert out is a, f"{msg}must return its input"
    compare(out, ref, msg)


def summarize(name, rows):
    df = pd.DataFrame(rows)
    aiter.logger.info("%s summary (markdown):\n%s", name, df.to_markdown(index=False))


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-i",
        "--input_shapes",
        nargs="*",
        type=dtypes.str2tuple,
        default=[
            (512,),
            (1280, 232, 256),
            (256, 256),
            (256, 8192),
            (256,),
            (1280, 32, 256),
            (384, 256),
            (384,),
            (65536,),
            (65536, 256),
            (1, 8, 256),
            (512, 256),
            (1280, 532, 256),
            (6144, 100, 96),
            (1, 100, 96),
            (6144, 16, 96),
            (6144, 1, 96),
            (6144, 289, 96),
            (289, 1),
            (6144, 16, 192),
            (192,),
            (6144, 8, 1),
            (1,),
        ],
        help="""Input shapes.
    e.g.: -i 1280,232,256""",
    )
    parser.add_argument(
        "-s",
        "--input_strides",
        nargs="*",
        type=dtypes.str2tuple,
        default=[
            (1,),
            (59392, 256, 1),
            (256, 1),
            (8192, 1),
            (1,),
            (8192, 256, 1),
            (256, 1),
            (1,),
            (1,),
            (256, 1),
            (2048, 256, 1),
            (256, 1),
            (136192, 256, 1),
            (9600, 96, 1),
            (9600, 96, 1),
            (16 * 96, 96, 1),
            (96, 96, 1),
            (289 * 96, 96, 1),
            (1, 1),
            (16 * 192, 192, 1),
            (1,),
            (8, 1, 1),
            (1,),
        ],
        help="""Input strides.
    e.g.: -s 59392,256,1""",
    )
    parser.add_argument(
        "-o",
        "--other_shapes",
        nargs="*",
        type=dtypes.str2tuple,
        default=[
            (512,),
            (1280, 232, 256),
            (256, 256),
            (256, 8192),
            (256,),
            (1280, 32, 256),
            (384, 256),
            (384,),
            (65536,),
            (65536, 256),
            (1, 8, 256),
            (512, 256),
            (1280, 532, 256),
            (1, 100, 96),
            (6144, 100, 96),
            (6144, 1, 96),
            (6144, 16, 96),
            (289, 1),
            (6144, 289, 96),
            (192,),
            (6144, 16, 192),
            (1,),
            (6144, 8, 1),
        ],
        help="""Other shapes.
    e.g.: -o 1280,232,256""",
    )
    parser.add_argument(
        "-os",
        "--other_strides",
        nargs="*",
        type=dtypes.str2tuple,
        default=[
            (1,),
            (59392, 256, 1),
            (256, 1),
            (8192, 1),
            (1,),
            (8192, 256, 1),
            (256, 1),
            (1,),
            (1,),
            (256, 1),
            (2048, 256, 1),
            (256, 1),
            (136192, 256, 1),
            (9600, 96, 1),
            (9600, 96, 1),
            (96, 96, 1),
            (16 * 96, 96, 1),
            (1, 1),
            (289 * 96, 96, 1),
            (1,),
            (16 * 192, 192, 1),
            (1,),
            (8, 1, 1),
        ],
        help="""Other strides.
    e.g.: -os 59392,256,1""",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        nargs="*",
        type=dtypes.str2Dtype,
        default=[dtypes.bf16],
        help="""Data types. Each one JIT-builds four more modules, so CI runs bf16 only.
    e.g.: -d bf16 fp16 fp32""",
    )
    parser.add_argument(
        "--op",
        nargs="*",
        choices=list(OPS),
        default=list(OPS),
        help="""Binary operators.
    e.g.: --op add mul""",
    )
    args = parser.parse_args()

    pairs = list(
        zip(
            args.input_shapes,
            args.input_strides,
            args.other_shapes,
            args.other_strides,
        )
    )
    rows = [
        test_binary(*pair, op, dtype)
        for dtype, op, pair in itertools.product(args.dtype, args.op, pairs)
    ]
    summarize("binary", rows)

    rows = [
        test_same_shape(case, op, dtype, inplace, rank)
        for dtype, op, case, inplace, rank in itertools.product(
            args.dtype, args.op, SAME_SHAPE_CASES, [False, True], [2, 1]
        )
    ]
    summarize("same_shape", rows)

    rows = [
        test_host_scalar(shape, scalar, op, dtype, inplace)
        for dtype, op, shape, scalar, inplace in itertools.product(
            args.dtype, args.op, HOST_SCALAR_SHAPES, HOST_SCALARS, [False, True]
        )
    ]
    if dtypes.bf16 in args.dtype and "mul" in args.op:
        rows += [
            test_host_scalar(shape, 0.5, "mul", dtypes.bf16, inplace)
            for shape, inplace in SCALAR_BITS_CASES
        ]
    summarize("host_scalar", rows)
    for dtype in args.dtype:
        test_stale_scalar_module(dtype)
        test_scalar_build_flushes(dtype)
        test_rank_over_limit(dtype)
        test_cpu_other(dtype)
        test_other_gpu(dtype)
        test_input_on_other_device(dtype)
        test_partial_overlap(dtype)
        test_inplace_self(dtype)
        test_requires_grad(dtype)

    # torch's subnormal results, in every build: through the flat kernels where the build keeps
    # denormals, through torch where it flushes them
    for dtype, op, inplace in itertools.product(
        args.dtype, [op for op in args.op if op in ("mul", "div")], [False, True]
    ):
        test_subnormal_scalar_result(op, dtype, inplace)
        test_subnormal_tail_result(op, dtype, inplace)

    # main's general kernels flush subnormal inputs and results in a build that flushes denormals,
    # as they always did, so these cases run only in a build that keeps them
    if keeps_denormals():
        rows = [
            test_subnormal_result(shape, other_shape, layout, op, dtype, inplace)
            for dtype, op, (shape, other_shape, layout), inplace in itertools.product(
                args.dtype,
                [op for op in args.op if op in ("mul", "div")],
                SUBNORMAL_CASES,
                [False, True],
            )
        ]
        summarize("subnormal_result", rows)


if __name__ == "__main__":
    main()
