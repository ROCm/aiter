# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Direct eager calls of `gemm_a8w8_bpreshuffle` and `per_token_quant_hip`.

Both ops, and the inner ops their bodies call (gemm_a8w8_bpreshuffle_ck and
_cktile, dynamic_per_token_scaled_quant), are registered with
``direct_eager=True``: on a plain eager call each runs its body without the
torch.ops dispatch. This checks on GPU that the direct calls give the
dispatched calls' bits, that every call the dispatch treats differently still
dispatches, and times both. Both paths record a profiler event of the op's
name; a direct call's carries the keyword input ``direct_eager``, which the
profiler records with ``record_shapes``. The "op" arm is the same call with
the direct calls turned off
(`calling_eager_bodies_directly(False)`), which is the path before this change.
It also checks that `compile_ops` keeps a looked-up entry only for such ops,
and that each op's bind decides the calls callers make.

Tensors are created with an explicit device: `torch.set_default_device` is a
TorchFunctionMode, under which every call dispatches.
"""

import argparse
import contextlib
import inspect
import itertools
import json
import os
import statistics
import subprocess
import sys
import time

import pandas as pd
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

import aiter
import aiter.ops.gemm_op_a8w8 as gop
from aiter import dtypes
from aiter.jit import core as jit_core
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.torch_guard import (
    calling_eager_bodies_directly,
    is_direct_call_event,
)
from aiter.ops import quant
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

BF16, FP16, FP8, I8 = dtypes.bf16, dtypes.fp16, dtypes.fp8, dtypes.i8
SUPPORTED_GFX = ["gfx942", "gfx950"]
CUSTOM_OPS = (
    "aiter::gemm_a8w8_bpreshuffle",
    "aiter::gemm_a8w8_bpreshuffle_ck",
    "aiter::gemm_a8w8_bpreshuffle_cktile",
    "aiter::per_token_quant_hip",
    "aiter::dynamic_per_token_scaled_quant",
)
CK = {"libtype": "ck", "splitK": 0}
CKTILE = {"libtype": "cktile", "splitK": 0}
# The single-target gfx950 PR wheel ships CKTile. Keep checking direct
# dispatch, logging and profiling against a real compiled entry without
# building plain CK in either the parent or the fresh child processes.
SKIP_CK = os.getenv("AITER_CI_SKIP_CK_GEMM_JIT") == "true"
CONFIGS = {"no row": None} if SKIP_CK else {"ck row": CK, "no row": None}
EAGER_ROW = CKTILE if SKIP_CK else CK
INNER_OP = "gemm_a8w8_bpreshuffle_" + EAGER_ROW["libtype"]


def _rand(*shape, dtype=BF16, scale=1.0):
    return torch.randn(*shape, device="cuda").mul_(scale).to(dtype)


@contextlib.contextmanager
def _routed(rows):
    """Serve the (M, N, K) of ``rows`` from ``rows``, None meaning no tuned row.

    Installed over `get_GEMM_config_with_quant_type`, which the op body calls
    through the module on every call; other shapes keep the tuned lookup.
    """
    real = gop.get_GEMM_config_with_quant_type

    def lookup(M, N, K, q_dtype_w, tuned_file=None):
        if (M, N, K) in rows:
            row = rows[M, N, K]
            return None if row is None else dict(row)
        return real(M, N, K, q_dtype_w, tuned_file)

    gop.get_GEMM_config_with_quant_type = lookup
    try:
        yield
    finally:
        gop.get_GEMM_config_with_quant_type = real


def _dispatched(fn):
    """``fn()`` with the direct calls turned off."""
    with calling_eager_bodies_directly(False):
        return fn()


def _custom_op_calls(fn):
    """``fn()``, and how many custom-op calls the dispatcher saw while it ran;
    an exception ``fn`` raises is returned in place of its result."""
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        try:
            result = fn()
        except (
            AssertionError,
            RuntimeError,
            TypeError,
            ValueError,
            NotImplementedError,
        ) as e:
            result = e
    calls = sum(
        e.name in CUSTOM_OPS and not is_direct_call_event(e) for e in prof.events()
    )
    return result, calls


def _gemm(xq, wq, x_scale, w_scale, **kwargs):
    return gop.gemm_a8w8_bpreshuffle(xq, wq, x_scale, w_scale, **kwargs)


def _quant(x, quant_dtype=FP8, **kwargs):
    return quant.per_token_quant_hip(x, quant_dtype=quant_dtype, **kwargs)


def _weight(n, k):
    """A preshuffled FP8 weight, its scales, and the weight unshuffled."""
    w, w_scale = aiter.pertoken_quant(_rand(n, k, scale=k**-0.5), quant_dtype=FP8)
    return shuffle_weight(w, layout=(16, 16)), w_scale, w


def _inputs(m, n, k):
    xq, x_scale = _quant(_rand(m, k))
    wq, w_scale, w = _weight(n, k)
    return xq, wq, x_scale, w_scale, w


def _gemm_reference(xq, w, x_scale, w_scale, dtype):
    """The dequantized product by torch in float32."""
    return ((xq.float() * x_scale) @ (w.float() * w_scale).t()).to(dtype)


def _check_bits(y, op_call, what):
    """``y`` must be the dispatched call's bits wherever its kernel is
    reproducible; returns whether the bits were compared."""
    samples = [_dispatched(op_call) for _ in range(2)]
    if torch.equal(samples[0], samples[1]) and not torch.equal(y, samples[0]):
        # Two agreeing samples do not make a kernel reproducible.
        samples += [_dispatched(op_call) for _ in range(4)]
    exact = all(torch.equal(s, samples[0]) for s in samples[1:])
    if exact:
        differ = int((y != samples[0]).sum())
        assert differ == 0, f"{what}: {differ} elements differ from the dispatch"
    return exact


def _without_backtrace(message):
    """``message`` up to and including its first "Exception raised from
    <function> at <file>:<line>" line, after which c10 lists the C++ backtrace;
    the whole ``message`` if it has no such line."""
    lines = message.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("Exception raised from"):
            return "\n".join(lines[: i + 1])
    return message


def _same_error(direct, dispatched, what):
    """The same exception type and message, but for the C++ backtrace: a
    dispatched call raises a kernel's c10 error through libtorch's dispatcher,
    so its backtrace lists more frames than a direct call's, in whichever
    format torch prints it."""
    assert type(direct) is type(dispatched), f"{what}: {direct!r} vs {dispatched!r}"
    assert _without_backtrace(str(direct)) == _without_backtrace(
        str(dispatched)
    ), f"{what}: {direct} vs {dispatched}"


def _same_outcome(fn, what):
    """``fn()`` direct and dispatched: the same exception, or the same bits.
    Returns the direct call's custom-op calls and whether bits were compared."""
    direct, calls = _custom_op_calls(fn)
    try:
        dispatched = _dispatched(fn)
    except (
        AssertionError,
        RuntimeError,
        TypeError,
        ValueError,
        NotImplementedError,
    ) as e:
        dispatched = e
    if isinstance(direct, Exception) or isinstance(dispatched, Exception):
        _same_error(direct, dispatched, what)
        return calls, None
    return calls, _check_bits(direct, fn, what)


def _same_quant(a, b):
    (qa, sa), (qb, sb) = a, b
    return torch.equal(qa.view(torch.uint8), qb.view(torch.uint8)) and torch.equal(
        sa, sb
    )


def _check_quant(x, q, scale, what):
    """``scale`` is the torch reference's, and every dequantized value is within
    one quantization step of ``x``."""
    _, ref_scale = aiter.pertoken_quant(x, quant_dtype=q.dtype)
    err = checkAllclose(ref_scale, scale, rtol=1e-3, atol=1e-3, msg=f"{what}: ")
    assert err == 0, f"{what}: {err:.2%} of the scales off the reference"
    xf = x.float()
    off = (q.float() * scale - xf).abs() > xf.abs() * 2**-3 + scale
    assert not off.any(), f"{what}: {int(off.sum())} values more than a step off"


def _host_us(fn, iters=50, runs=10):
    """Host time of one call in us: the median over ``runs`` runs of ``iters``
    calls queued back to back, after one run discarded. Each run starts on an
    idle device, so a long kernel does not fill the queue and block the host."""
    samples = []
    for _ in range(runs + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter() - start) / iters * 1e6)
    torch.cuda.synchronize()
    return statistics.median(samples[1:])


# Each arm is timed four times, in ABBA order twice, so that neither arm is
# always the one timed first; the tables report the medians. The "op" arm runs
# with the direct calls turned off, the "eager" arm with them on.
TIMING_ORDER = ("op", "eager", "eager", "op") * 2


def _time(fn, what):
    """Median device us (`run_perftest`) and host us (`_host_us`) per call of
    ``fn`` in each arm over `TIMING_ORDER`; each device time is logged."""
    runs = {"op": ([], []), "eager": ([], [])}
    for name in TIMING_ORDER:
        device, host = runs[name]
        with calling_eager_bodies_directly(name != "op"):
            device.append(run_perftest(fn)[1])
            host.append(_host_us(fn))
    aiter.logger.info(
        "%s: device us per run %s",
        what,
        {name: [round(us, 2) for us in device] for name, (device, _) in runs.items()},
    )
    return {
        name: (statistics.median(device), statistics.median(host))
        for name, (device, host) in runs.items()
    }


def _row(case, calls, custom_op, bitwise=None):
    """A row of the path table: the call reached a custom op iff ``custom_op``."""
    path = "custom op" if calls else "direct"
    assert bool(calls) == custom_op, f"{case}: took the {path} path"
    return {"case": case, "path": path, "custom-op calls": calls, "bitwise": bitwise}


@benchmark()
def test_gemm(m, n, k, dtype, config):
    """The direct GEMM against the dispatched one, for a CK row or no row."""
    xq, wq, x_scale, w_scale, w = _inputs(m, n, k)

    def call():
        return _gemm(xq, wq, x_scale, w_scale, dtype=dtype)

    ref = _gemm_reference(xq, w, x_scale, w_scale, dtype)
    flops = 2 * m * n * k
    nbytes = (m * k + n * k) * xq.element_size() + m * n * ref.element_size()
    ret = {"gfx": get_gfx_runtime()}
    with _routed({(m, n, k): CONFIGS[config]}):
        y, calls = _custom_op_calls(call)
        assert calls == 0, f"{m}x{n}x{k}: the call reached a custom op"
        assert y.dtype == dtype and y.shape == (m, n)
        ret["bitwise"] = _check_bits(y, call, f"GEMM {m}x{n}x{k}")
        for name, out in (("op", _dispatched(call)), ("eager", call())):
            err = checkAllclose(ref.float(), out.float(), msg=f"{name}: ")
            assert err == 0, f"{name}: {err:.2%} of elements off the reference"
            ret[f"{name} err"] = err
        timed = _time(call, f"GEMM {m}x{n}x{k} {dtype} {config}")
        for name, (us, host_us) in timed.items():
            ret[f"{name} us"] = us
            ret[f"{name} host us"] = host_us
            ret[f"{name} TFLOPS"] = flops / us / 1e6
            ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


@benchmark()
def test_quant(shape, in_dtype, quant_dtype):
    """The direct quant against the dispatched one."""
    x = _rand(*shape, dtype=in_dtype, scale=3.0)

    def call():
        return _quant(x, quant_dtype=quant_dtype)

    (q, scale), calls = _custom_op_calls(call)
    assert calls == 0, f"{shape}: the call reached a custom op"
    assert q.dtype == quant_dtype and q.shape == x.shape
    assert scale.dtype == dtypes.fp32 and scale.shape == (*shape[:-1], 1)
    assert _same_quant((q, scale), _dispatched(call)), "not the dispatch's bits"
    nbytes = x.numel() * (x.element_size() + q.element_size())
    ret = {"gfx": get_gfx_runtime()}
    for name, out in (("op", _dispatched(call)), ("eager", call())):
        _check_quant(x, *out, name)
    timed = _time(call, f"quant {shape} {in_dtype} -> {quant_dtype}")
    for name, (us, host_us) in timed.items():
        ret[f"{name} us"] = us
        ret[f"{name} host us"] = host_us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


def check_error_comparison():
    """How `_same_outcome` compares errors, without a GPU: a direct call's c10
    error and the dispatched call's are the same error when only the backtrace
    after their "Exception raised from" line differs, in either format below,
    and not when the message, that line or the type differs."""

    def c10(backtrace, message="This GEMM is not supported!", line=207):
        where = f"Exception raised from impl at common.cuh:{line}"
        return RuntimeError(
            "\n".join([message, f"{where} (most recent call first):", *backtrace, ""])
        )

    # The direct and the dispatched call's backtrace: c10's frames as heavy
    # CI's gfx950 run printed them, and torch's symbolized traceback (made up,
    # in its format).
    frames = [
        "frame #0: c10::Error::Error(c10::SourceLocation, std::string) + 0x98",
        "frame #2: <unknown function> + 0x16426d (0x7f in module.so)",
        "<omitting python frames>",
    ]
    symbolized = [
        "C++ CapturedTraceback:",
        "#5 c10::Error::Error(c10::SourceLocation, std::string) from ??:0",
        "#7 rowwise_heuristic_dispatch(int, int, int) from gemm.cu:99",
    ]
    backtraces = {
        "frames": (
            frames,
            frames + ["frame #9: <unknown function> + 0xaec40f (libtorch_python.so)"],
        ),
        "symbolized": (
            symbolized,
            symbolized + ["#12 c10::Dispatcher::callBoxed(...) from ??:0"],
        ),
    }

    def outcome(*errors):
        pending = list(errors)

        def fn():
            raise pending.pop(0)

        return _same_outcome(fn, "check_error_comparison")

    same = RuntimeError("no backtrace")
    assert outcome(same, RuntimeError(str(same))) == (0, None)
    differing = {
        "message without a backtrace": (RuntimeError("a"), RuntimeError("b")),
    }
    for form, (direct, dispatched) in backtraces.items():
        assert outcome(c10(direct), c10(dispatched)) == (0, None), form
        differing[f"message, {form}"] = (
            c10(direct),
            c10(dispatched, message="Unsupported K!"),
        )
        differing[f"place raised, {form}"] = (c10(direct), c10(dispatched, line=203))
        differing[f"type, {form}"] = (c10(direct), ValueError(str(c10(dispatched))))
    for case, errors in differing.items():
        try:
            outcome(*errors)
        except AssertionError:
            continue
        raise AssertionError(f"errors of a different {case} compared as the same")


def _first_calls():
    """`check_first_calls`'s child: the first GEMMs of a process are an XQ with
    no rows and a CKTile row, then optionally CK, then a quant. The
    inputs' own quant is the process's first quant."""
    xq, wq, x_scale, w_scale, _ = _inputs(64, 256, 512)
    tq, twq, tx_scale, tw_scale, _ = _inputs(2112, 2560, 3072)
    calls = [
        ("an XQ with no rows", lambda: _gemm(xq[:0], wq, x_scale[:0], w_scale)),
        ("a CKTile row", lambda: _gemm(tq, twq, tx_scale, tw_scale)),
    ]
    if not SKIP_CK:
        calls += [
            (f"a CK row, call {i}", lambda: _gemm(xq, wq, x_scale, w_scale))
            for i in range(1, 4)
        ]
    calls += [("a quant", lambda: _quant(_rand(64, 512))[0])]
    steps = []
    with _routed({(64, 256, 512): EAGER_ROW, (2112, 2560, 3072): CKTILE}):
        for case, fn in calls:
            y, n = _custom_op_calls(fn)
            assert not isinstance(y, Exception), f"{case}: {y}"
            steps.append({"case": case, "calls": n, "shape": list(y.shape)})
    print(json.dumps(steps))


def _child(entry, env=None):
    """The last stdout line of ``test_a8w8_eager.<entry>()`` run in a new
    process, as JSON, and the child's stderr."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = (
        f"import sys; sys.path.insert(0, {here!r}); "
        f"import test_a8w8_eager as t; t.{entry}()"
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert child.returncode == 0, child.stderr[-4000:]
    return (
        json.loads(child.stdout.strip().splitlines()[-1]),
        child.stdout + child.stderr,
    )


def check_first_calls():
    """In a new process every call is direct from the first one on, while the
    modules are still to be loaded: an XQ with no rows (answered before any
    kernel), a CKTile row, optional CK rows and a quant."""
    steps, _ = _child("_first_calls")
    assert steps[0]["shape"] == [0, 256], steps[0]
    return [
        _row(f"first calls of a process, {s['case']}", s["calls"], False) for s in steps
    ]


def _logged_calls():
    """`check_argument_logging`'s child: a GEMM and a quant, three times."""
    xq, wq, x_scale, w_scale, _ = _inputs(64, 256, 512)
    x = _rand(64, 512)
    calls = []
    with _routed({(64, 256, 512): EAGER_ROW}):
        for _ in range(3):
            calls.append(_custom_op_calls(lambda: _quant(x))[1])
            calls.append(_custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))[1])
    print(json.dumps(calls))


def check_argument_logging():
    """With AITER_LOG_MORE=2 set at start, which logs the arguments of every
    bound C++ call, the direct calls still log them, every time."""
    calls, output = _child("_logged_calls", env={**os.environ, "AITER_LOG_MORE": "2"})
    gemm_logs = output.count(f"calling {INNER_OP}(")
    quant_logs = output.count("calling dynamic_per_token_scaled_quant(")
    # _inputs' own quant logs once more.
    assert gemm_logs == 3 and quant_logs == 4, (gemm_logs, quant_logs)
    return [
        _row(
            f"AITER_LOG_MORE=2, {('quant', 'GEMM')[i % 2]} call {i // 2 + 1}", c, False
        )
        for i, c in enumerate(calls)
    ]


def check_gemm_args():
    """GEMM calls the op body rejects or treats specially: direct and
    dispatched give the same error or the same bits, and a call the dispatch
    handles differently (autograd) still dispatches."""
    m, n, k = 64, 256, 512
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    rows = []
    with _routed({(m, n, k): EAGER_ROW}):
        cases = [
            ("FP8 bias", lambda: _gemm(xq, wq, x_scale, w_scale, bias=w_scale[:, 0])),
            (
                "float32 output",
                lambda: _gemm(xq, wq, x_scale, w_scale, dtype=torch.float32),
            ),
            ("BF16 XQ, FP8 WQ", lambda: _gemm(xq.to(BF16), wq, x_scale, w_scale)),
            ("FP8 XQ, BF16 WQ", lambda: _gemm(xq, wq.to(BF16), x_scale, w_scale)),
            ("3-D XQ", lambda: _gemm(xq.view(4, m // 4, k), wq, x_scale, w_scale)),
            ("an XQ with no rows", lambda: _gemm(xq[:0], wq, x_scale[:0], w_scale)),
        ]
        for case, fn in cases:
            calls, exact = _same_outcome(fn, f"GEMM, {case}")
            rows.append(_row(f"GEMM, {case}", calls, False, exact))

        ws = w_scale.clone().requires_grad_(True)
        _, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, ws))
        rows.append(_row("GEMM, w_scale requires grad", calls, True))
        with torch.no_grad():
            y, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, ws))
        exact = _check_bits(y, lambda: _gemm(xq, wq, x_scale, w_scale), "no_grad")
        rows.append(_row("GEMM, under no_grad", calls, False, exact))

    # The op body zero-pads XQ to a K-padded weight's K.
    wq_pad, w_scale_pad, _ = _weight(n, k + 128)
    with _routed({(m, n, k): EAGER_ROW}):
        calls, exact = _same_outcome(
            lambda: _gemm(xq, wq_pad, x_scale, w_scale_pad), "K-padded weight"
        )
    rows.append(_row("GEMM, K-padded weight", calls, False, exact))

    m, n, k = 2112, 2560, 3072
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    with _routed({(m, n, k): CKTILE}):
        calls, exact = _same_outcome(lambda: _gemm(xq, wq, x_scale, w_scale), "CKTile")
    rows.append(_row("GEMM, CKTile row", calls, False, exact))
    # The CKTile entry's stub calls the output `out`, its binding `Out`; the
    # dispatch hands it over positionally, and so must a direct call.
    calls, exact = _same_outcome(
        lambda: gop.gemm_a8w8_bpreshuffle_cktile(
            xq, wq, x_scale, w_scale, out=torch.empty(m, n, dtype=BF16, device="cuda")
        ),
        "CKTile entry, out=",
    )
    rows.append(_row("CKTile entry, out= by keyword", calls, False, exact))
    return rows


def check_int8_bias():
    """An INT8 GEMM with a bias (#8498 fuses it on gfx950): direct and
    dispatched run the same body. On gfx950 they give the same bits within the
    reference's tolerance; elsewhere both raise the body's NotImplementedError."""
    m, n, k = 64, 256, 512
    x = _rand(m, k)
    w = _rand(n, k, scale=k**-0.5)
    xq, x_scale = aiter.pertoken_quant(x, quant_dtype=I8)
    wq, w_scale = aiter.pertoken_quant(w, quant_dtype=I8)
    wq = shuffle_weight(wq, layout=(16, 16))
    bias = _rand(n, dtype=torch.float32)
    calls, exact = _same_outcome(
        lambda: _gemm(xq, wq, x_scale, w_scale, bias=bias), "INT8 with a bias"
    )
    if get_gfx_runtime() == "gfx950":
        assert exact is not None, "INT8 with a bias raised on gfx950"
        y = _gemm(xq, wq, x_scale, w_scale, bias=bias)
        wf = aiter.pertoken_quant(w, quant_dtype=I8)[0].float()
        ref = (xq.float() * x_scale) @ (wf * w_scale).t() + bias
        err = checkAllclose(ref, y.float(), rtol=1e-2, atol=1e-2, msg="INT8 bias: ")
        assert err == 0, f"INT8 with a bias: {err:.2%} of elements off the reference"
    return [_row("GEMM, INT8 with a bias", calls, False, exact)]


def check_quant_args():
    """Quant calls the op body rejects or treats specially."""
    x = _rand(64, 512)
    calls, _ = _same_outcome(
        lambda: _quant(x, scale=torch.ones(1, device="cuda")), "static scale"
    )
    rows = [_row("quant, static scale", calls, False)]
    xg = x.clone().requires_grad_(True)
    _, calls = _custom_op_calls(lambda: _quant(xg))
    rows.append(_row("quant, x requires grad", calls, True))
    with torch.no_grad():
        out, calls = _custom_op_calls(lambda: _quant(xg))
    assert _same_quant(out, _dispatched(lambda: _quant(x))), "under no_grad"
    rows.append(_row("quant, under no_grad", calls, False, True))

    num_rows = torch.tensor([100], dtype=torch.int32, device="cuda")
    x = _rand(256, 2560)
    (q, s), calls = _custom_op_calls(lambda: _quant(x, num_rows=num_rows))
    q_op, s_op = _dispatched(lambda: _quant(x, num_rows=num_rows))
    assert _same_quant((q[:100], s[:100]), (q_op[:100], s_op[:100]))
    rows.append(_row("quant, num_rows", calls, False, True))
    # A bool for an int parameter: the dispatch converts it, so it dispatches.
    out, calls = _custom_op_calls(lambda: _quant(x, num_rows_factor=True))
    assert _same_quant(out, _dispatched(lambda: _quant(x, num_rows_factor=1)))
    rows.append(_row("quant, a bool for num_rows_factor", calls, True, True))
    return rows


def check_modes():
    """Under dispatch or function modes, with fake tensors and on the meta
    device both ops reach their custom ops."""
    m, n, k = 64, 256, 512
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    x = _rand(m, k)
    rows = []
    with _routed({(m, n, k): EAGER_ROW}):
        seen = []

        class Record(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                seen.append(str(func))
                return func(*args, **(kwargs or {}))

        class Passthrough(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        with Record():
            _quant(x)
            _gemm(xq, wq, x_scale, w_scale)
        for op in ("per_token_quant_hip", "gemm_a8w8_bpreshuffle"):
            calls = sum(name.startswith(f"aiter.{op}.") for name in seen)
            rows.append(_row(f"TorchDispatchMode, {op}", calls, True))
        with Passthrough():
            _, calls = _custom_op_calls(lambda: _quant(x))
            rows.append(_row("TorchFunctionMode, quant", calls, True))
            _, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
            rows.append(_row("TorchFunctionMode, GEMM", calls, True))

        with FakeTensorMode():
            xf = torch.empty(m, k, dtype=BF16, device="cuda")
            (qf, sf), calls = _custom_op_calls(lambda: _quant(xf))
            rows.append(_row("FakeTensorMode, quant", calls, True))
            wf = torch.empty(n, k, dtype=FP8, device="cuda")
            wsf = torch.empty(n, 1, dtype=dtypes.fp32, device="cuda")
            yf, calls = _custom_op_calls(lambda: _gemm(qf, wf, sf, wsf))
            rows.append(_row("FakeTensorMode, GEMM", calls, True))
        assert isinstance(qf, FakeTensor) and tuple(sf.shape) == (m, 1)
        assert isinstance(yf, FakeTensor) and tuple(yf.shape) == (m, n)
        # Fake tensors outside their mode still have to reach the ops' fakes.
        yf, calls = _custom_op_calls(lambda: _gemm(qf, wf, sf, wsf))
        assert isinstance(yf, FakeTensor)
        rows.append(_row("fake tensors outside their mode, GEMM", calls, True))
        # Meta tensors reach the fakes too, not the kernels.
        xm = torch.empty(m, k, dtype=BF16, device="meta")
        (qm, sm), calls = _custom_op_calls(lambda: _quant(xm))
        assert qm.is_meta and tuple(sm.shape) == (m, 1)
        rows.append(_row("meta tensors, quant", calls, True))
        wm = torch.empty(n, k, dtype=FP8, device="meta")
        wsm = torch.empty(n, 1, dtype=dtypes.fp32, device="meta")
        ym, calls = _custom_op_calls(lambda: _gemm(qm, wm, sm, wsm))
        assert ym.is_meta and tuple(ym.shape) == (m, n)
        rows.append(_row("meta tensors, GEMM", calls, True))
    return rows


def check_replaced_lookup():
    """A function installed over `get_GEMM_config_with_quant_type` is asked
    once on every direct call, and its answer is never cached."""
    m, n, k = 128, 256, 1024
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    asked = []

    def lookup(M, N, K, q_dtype_w, tuned_file=None):
        asked.append((M, N, K))
        return dict(EAGER_ROW)

    real = gop.get_GEMM_config_with_quant_type
    gop.get_GEMM_config_with_quant_type = lookup
    try:
        rows = []
        for i in range(1, 3):
            y, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
            assert asked == [(m, n, k)] * i
            rows.append(_row(f"replaced lookup, call {i}", calls, False))
        assert torch.equal(y, _dispatched(lambda: _gemm(xq, wq, x_scale, w_scale)))
        assert len(asked) == 3, "the dispatched call asks the replaced lookup too"
    finally:
        gop.get_GEMM_config_with_quant_type = real
    return rows


def check_rebound_ops():
    """With an inner op replaced, the direct body calls the replacement: it
    looks the inner op up through its module on every call."""
    m, n, k = 64, 256, 512
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    x = _rand(m, k)
    inner, dq = getattr(gop, INNER_OP), quant.dynamic_per_token_scaled_quant
    called = []

    def inner_spy(*args, **kwargs):
        called.append(INNER_OP)
        return inner(*args, **kwargs)

    def dq_spy(*args, **kwargs):
        called.append("quant")
        return dq(*args, **kwargs)

    setattr(gop, INNER_OP, inner_spy)
    quant.dynamic_per_token_scaled_quant = dq_spy
    try:
        with _routed({(m, n, k): EAGER_ROW}):
            _, quant_calls = _custom_op_calls(lambda: _quant(x))
            _, gemm_calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
    finally:
        setattr(gop, INNER_OP, inner)
        quant.dynamic_per_token_scaled_quant = dq
    assert called == ["quant", INNER_OP], called
    return [
        _row("quant, inner op replaced", quant_calls, False),
        _row("GEMM, inner op replaced", gemm_calls, False),
    ]


def check_profiler_inputs():
    """With record_shapes, a direct GEMM records the op and its inner entry as
    the dispatch does, with the same input shapes, marked direct_eager. With
    the direct calls turned off, the inner entry, which `compile_ops` registers,
    dispatches as well."""
    m, n, k = 64, 256, 512
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    with (
        _routed({(m, n, k): EAGER_ROW}),
        profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof,
    ):
        _gemm(xq, wq, x_scale, w_scale)
        _dispatched(lambda: _gemm(xq, wq, x_scale, w_scale))
    shapes = {}
    for op in (CUSTOM_OPS[0], f"aiter::{INNER_OP}"):
        events = [e for e in prof.events() if e.name == op]
        direct = [e for e in events if is_direct_call_event(e)]
        dispatched = [e for e in events if not is_direct_call_event(e)]
        found = [
            (getattr(e, "kwinputs", None), e.cpu_parent and e.cpu_parent.name)
            for e in events
        ]
        assert (len(direct), len(dispatched)) == (1, 1), (op, found)
        assert not direct[0].is_user_annotation, f"{op}: recorded without inputs"
        assert direct[0].input_shapes == dispatched[0].input_shapes, op
        shapes[op] = direct[0].input_shapes
    aiter.logger.info("profiler inputs of direct calls: %s", shapes)


def check_bind():
    """Each opted-in op's bind decides the calls as callers and the op bodies
    make them: it runs them directly, records every parameter's value as
    Python binds the call (defaults filled in), and hands the body those
    objects."""
    m, n, k = 64, 256, 512
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)
    y = torch.empty(m, n, dtype=BF16, device="cuda")
    x = _rand(m, k)
    q = torch.empty(x.shape, dtype=FP8, device="cuda")
    scale = torch.empty(m, 1, dtype=dtypes.fp32, device="cuda")
    calls = [
        (gop.gemm_a8w8_bpreshuffle, (xq, wq, x_scale, w_scale), {}),
        (gop.gemm_a8w8_bpreshuffle, (xq, wq, x_scale, w_scale), {"dtype": FP16}),
        (gop.gemm_a8w8_bpreshuffle_ck, (xq, wq, x_scale, w_scale, y, 0), {}),
        (gop.gemm_a8w8_bpreshuffle_cktile, (xq, wq, x_scale, w_scale, y, 0), {}),
        (quant.per_token_quant_hip, (x,), {"quant_dtype": FP8}),
        (
            quant.dynamic_per_token_scaled_quant,
            (q, x, scale),
            {"num_rows": None, "num_rows_factor": 1},
        ),
    ]
    decided = []
    for op, args, kwargs in calls:
        eager = op._eager_args
        call = eager.bind(*args, **kwargs)
        assert call, eager.name
        body_args, body_kwargs, values = call
        bound = inspect.signature(op).bind(*args, **kwargs)
        bound.apply_defaults()
        assert list(map(id, values)) == list(map(id, bound.arguments.values()))
        assert list(map(id, body_args)) == list(map(id, values[: len(body_args)]))
        names = list(bound.signature.parameters)
        for name, value in body_kwargs.items():
            assert value is values[names.index(name)], (eager.name, name)
        decided.append(
            f"{eager.name}: {len(body_args)} positional, {sorted(body_kwargs)}"
        )
    aiter.logger.info("binds decided: %s", decided)


def check_entry_cache():
    """`compile_ops` keeps a looked-up entry only for an op registered with
    direct_eager: after its first call dynamic_per_token_scaled_quant no longer
    asks `get_module` for module_quant, while dynamic_per_tensor_quant, an op of
    the same module that does not opt in, asks on every call, as on main."""
    x = _rand(64, 512)
    q = torch.empty(x.shape, dtype=FP8, device="cuda")
    scale = torch.empty(1, dtype=dtypes.fp32, device="cuda")
    _quant(x)
    quant.dynamic_per_tensor_quant(q, x, scale)
    real, asked = jit_core.get_module, []

    def counting(md_name):
        asked.append(md_name)
        return real(md_name)

    jit_core.get_module = counting
    try:
        for _ in range(2):
            _quant(x)
        opted = asked.count("module_quant")
        for _ in range(2):
            quant.dynamic_per_tensor_quant(q, x, scale)
        other = asked.count("module_quant") - opted
    finally:
        jit_core.get_module = real
    aiter.logger.info(
        "entry cache: module_quant looked up %d times in 2 quants (direct_eager), "
        "%d times in 2 calls of dynamic_per_tensor_quant (not opted in)",
        opted,
        other,
    )
    assert opted == 0, f"a direct_eager op looked its module up {opted} times"
    assert other == 2, f"an op that does not opt in looked it up {other} times"


def check_plugin_route():
    """The GEMM's route runs inside its body, so a direct call is routed as a
    dispatched one is: a provider that serves it runs, one that declines
    leaves it to the native path, and with none enabled the route runs the
    native path at once. The route decides once, in one place."""
    from aiter import plugin

    m, n, k = 128, 256, 1024
    xq, wq, x_scale, w_scale, _ = _inputs(m, n, k)

    def run(XQ, WQ, x_scale, w_scale, bias, dtype, check):
        return torch.full((XQ.shape[0], WQ.shape[0]), 7.0, dtype=dtype, device="cuda")

    class Provider:
        name = "eager-test"
        api_versions = (plugin.API_VERSION,)
        op_versions = ("gemm_a8w8_bpreshuffle",)
        serve = True

        def select(self, op, args, kwargs):
            if not self.serve:
                return None
            return plugin.KernelCandidate(
                provider=self.name,
                kernel_id="sevens",
                artifact_digest="sha256:0",
                run=run,
            )

    class EntryPoint:
        name = Provider.name

        def load(self):
            return provider

    provider = Provider()
    entry_points = plugin._entry_points
    plugin._entry_points = lambda: (EntryPoint(),)
    plugin._reset_for_testing()
    rows = []
    try:
        with _routed({(m, n, k): EAGER_ROW}):
            plugin.configure(enable=(Provider.name,), source="test_a8w8_eager")
            y, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
            assert bool((y == 7).all()), "the provider did not run"
            assert plugin.last_decision().route == "provider"
            rows.append(_row("GEMM, plugin serves the call", calls, False))
            provider.serve = False
            y, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
            assert plugin.last_decision().route == "native"
            exact = _check_bits(
                y, lambda: _gemm(xq, wq, x_scale, w_scale), "plugin declines"
            )
            rows.append(_row("GEMM, plugin enabled, declines", calls, False, exact))
            plugin.configure(enable=(), source="test_a8w8_eager")
            y, calls = _custom_op_calls(lambda: _gemm(xq, wq, x_scale, w_scale))
            exact = _check_bits(
                y, lambda: _gemm(xq, wq, x_scale, w_scale), "nothing enabled"
            )
            rows.append(_row("GEMM, plugin with nothing enabled", calls, False, exact))
    finally:
        plugin._entry_points = entry_points
        plugin._reset_for_testing()
    return rows


def check_compile():
    """torch.compile records both custom ops and gives the eager bits."""
    m, n, k = 256, 512, 1024
    x = _rand(m, k)
    wq, w_scale, _ = _weight(n, k)
    targets = []

    def backend(gm, example_inputs):
        targets.extend(str(node.target) for node in gm.graph.nodes)
        return gm.forward

    def fn(x, wq, w_scale):
        xq, x_scale = _quant(x)
        return _gemm(xq, wq, x_scale, w_scale)

    torch._dynamo.reset()
    with _routed({(m, n, k): EAGER_ROW}):
        y = torch.compile(fn, backend=backend, fullgraph=True)(x, wq, w_scale)
        assert torch.equal(y, _dispatched(lambda: fn(x, wq, w_scale)))
    ops = sum(
        t in ("aiter.gemm_a8w8_bpreshuffle", "aiter.per_token_quant_hip")
        for t in targets
    )
    assert ops == 2, f"the compiled graph holds {ops} of the 2 custom ops"
    return [_row("torch.compile, custom ops in the graph", ops, True)]


def check_no_recompile():
    """Compiled code holds no guard on the switch of the direct calls: turning
    them off after compiling does not recompile it."""
    m, n, k = 256, 512, 1024
    x = _rand(m, k)
    wq, w_scale, _ = _weight(n, k)

    def fn(x, wq, w_scale):
        xq, x_scale = _quant(x)
        return _gemm(xq, wq, x_scale, w_scale)

    torch._dynamo.reset()
    with _routed({(m, n, k): EAGER_ROW}):
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        compiled(x, wq, w_scale)
        with (
            calling_eager_bodies_directly(False),
            torch._dynamo.config.patch(error_on_recompile=True),
        ):
            y, calls = _custom_op_calls(lambda: compiled(x, wq, w_scale))
    assert not isinstance(y, Exception), f"recompiled: {y}"
    return [_row("torch.compile, call after turning the direct calls off", calls, True)]


def check_cuda_graph():
    """Both direct calls captured in a CUDA graph replay to the dispatched
    calls' bits."""
    m, n, k = 2112, 8192, 2560
    x = _rand(m, k)
    wq, w_scale, _ = _weight(n, k)
    rows = []
    with _routed({(m, n, k): EAGER_ROW}):
        xq, x_scale = _quant(x)  # load both modules outside the capture
        _gemm(xq, wq, x_scale, w_scale)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()

        def capture():
            with torch.cuda.graph(graph, stream=stream):
                q, s = _quant(x)
                return q, s, _gemm(q, wq, s, w_scale)

        (q, s, y), calls = _custom_op_calls(capture)
        torch.cuda.current_stream().wait_stream(stream)
        for i in range(2):
            x.copy_(_rand(m, k))
            graph.replay()
            torch.cuda.synchronize()
            q_op, s_op = _dispatched(lambda: _quant(x))
            assert _same_quant((q, s), (q_op, s_op)), "replay: quant differs"
            exact = _check_bits(
                y, lambda q=q_op, s=s_op: _gemm(q, wq, s, w_scale), "replay"
            )
            rows.append(_row(f"CUDA graph, replay {i}", calls, False, exact))
        graph.reset()
    return rows


def summarize(name, rows):
    df = pd.DataFrame(rows)
    aiter.logger.info("%s (markdown):\n%s", name, df.to_markdown(index=False))


def main():
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning("a8w8 direct eager calls: %s not covered", gfx)
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="direct eager calls of gemm_a8w8_bpreshuffle and "
        "per_token_quant_hip vs the dispatch",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[BF16, FP16],
        help="GEMM output and quant input dtypes. e.g.: -d bf16",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        # FP8 linear layers of Qwen3.8-Flash-Next PTPC FP8 at TP2 (GDN in/out
        # projections, attention qkv/o) for a 2112-token prefill chunk, and
        # small batches.
        default=[
            (2112, 8192, 2560),
            (2112, 2560, 3072),
            (2112, 6656, 2560),
            (2112, 3584, 2560),
            (1, 8192, 2560),
            (33, 2560, 3072),
        ],
        help="GEMM M,N,K shapes. e.g.: -s 2112,8192,2560",
    )
    args = parser.parse_args()

    check_error_comparison()
    paths = check_first_calls()

    df = [
        test_gemm(m, n, k, dtype, config)
        for (m, n, k), dtype, config in itertools.product(args.mnk, args.dtype, CONFIGS)
    ]
    summarize("gemm_a8w8_bpreshuffle direct eager call vs dispatch", df)
    df = [
        test_quant(shape, in_dtype, quant_dtype)
        for shape, in_dtype, quant_dtype in itertools.product(
            [(2112, 2560), (1, 3072), (4, 33, 2560)], args.dtype, [FP8, I8]
        )
    ]
    summarize("per_token_quant_hip direct eager call vs dispatch", df)

    paths += check_gemm_args()
    paths += check_int8_bias()
    paths += check_quant_args()
    paths += check_modes()
    paths += check_replaced_lookup()
    paths += check_rebound_ops()
    check_entry_cache()
    check_profiler_inputs()
    check_bind()
    paths += check_plugin_route()
    paths += check_compile()
    paths += check_no_recompile()
    paths += check_cuda_graph()
    paths += check_argument_logging()
    summarize("a8w8 direct eager call checks", paths)


if __name__ == "__main__":
    main()
