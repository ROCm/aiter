# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The collective routes do not choose a kernel by an operand's alignment.

A rank whose operand starts off a 16-byte boundary must answer each route's
predicate as its aligned peers do, and the route must hand its kernel an
aligned copy (and write an unaligned output through an aligned one). No GPU or
process group is needed: the communicators are stubs and the kernels mocks
that record what they were given. The same routes run on GPUs in
op_tests/multigpu_tests/test_custom_allreduce_rank_align.py.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from aiter.dist.device_communicators import custom_all_reduce as car
from aiter.dist.device_communicators import flydsl_backends as fb
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

CPU = torch.device("cpu")
needs_flydsl = pytest.mark.skipif(
    not car._FLY_IMPORT_OK, reason="flydsl is not importable"
)


def off(t):
    """t's values one element past a 16-byte boundary (2 bytes for bf16)."""
    view = torch.empty(t.numel() + 1, dtype=t.dtype)[1:].view(t.shape)
    view.copy_(t)
    assert view.data_ptr() % 16
    return view


def values(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(torch.bfloat16)


def recorder(writes=None):
    """A kernel mock: records its tensor arguments and, if asked, fills the
    output (argument writes) with ones."""
    calls = []

    def kernel(*args, **kwargs):
        calls.append(args)
        if writes is not None:
            args[writes].fill_(1)

    kernel.calls = calls
    return kernel


def aligned(t):
    return t.data_ptr() % 16 == 0


def _ca(**attrs):
    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca.disabled = False
    ca._ptr = 0  # close() disposes nothing
    ca.world_size = 2
    ca.fully_connected = True
    ca._IS_CAPTURING = False
    ca.max_size = 1 << 30
    ca.device = CPU
    ca._pool = {"input": SimpleNamespace(data_ptr=1 << 20, max_size=1 << 30)}
    for k, v in attrs.items():
        setattr(ca, k, v)
    return ca


def test_all_reduce_add_takes_unaligned_operands_and_copies_them():
    kernel = recorder()
    ca = _ca(_ops_all_reduce_add=kernel)
    ca.should_custom_ar = lambda inp: True
    x, y = values(8, 64, seed=1), values(8, 64, seed=2)
    for inp, addend in ((x, y), (off(x), y), (x, off(y)), (off(x), off(y))):
        assert ca.should_custom_ar_add(inp, addend)
        ca.custom_all_reduce_add(inp, addend)
        _, got_inp, got_add, *_ = kernel.calls[-1]
        assert aligned(got_inp) and aligned(got_add)
        assert torch.equal(got_inp, inp) and torch.equal(got_add, addend)
        # an aligned operand is passed as is, not copied
        assert (got_inp is inp) == aligned(inp) and (got_add is addend) == aligned(
            addend
        )


def test_all_reduce_add_predicate_still_checks_layout():
    ca = _ca(_ops_all_reduce_add=recorder())
    ca.should_custom_ar = lambda inp: True
    x = values(8, 64)
    assert not ca.should_custom_ar_add(x, x.t().contiguous().t())
    assert not ca.should_custom_ar_add(x, x.float())
    assert not ca.should_custom_ar_add(x, x[:4])


@pytest.mark.parametrize("which", ["inp", "add_b", "add_c", "out"])
def test_all_gather_lastdim_add_takes_unaligned_operands(which):
    kernel = recorder(writes=2)  # (ptr, inp, out, add_b, add_c, reg, reg_bytes)
    ca = _ca(_ops_all_gather_lastdim_add=kernel)
    rows, n = 4, 64
    t = {
        "inp": values(rows, n, seed=3),
        "add_b": values(rows, 2 * n, seed=4),
        "add_c": values(rows, 2 * n, seed=5),
        "out": torch.zeros(rows, 2 * n, dtype=torch.bfloat16),
    }
    t[which] = off(t[which])
    assert ca.should_custom_ag_lastdim_add(t["inp"])
    got = ca.all_gather_lastdim_add(t["inp"], t["add_b"], t["add_c"], out=t["out"])
    _, k_inp, k_out, k_add_b, k_add_c, _, _ = kernel.calls[-1]
    for name, k in (("inp", k_inp), ("add_b", k_add_b), ("add_c", k_add_c)):
        assert aligned(k) and torch.equal(k, t[name]), name
    assert aligned(k_out)
    # the caller's out holds what the kernel wrote, through a copy if unaligned
    assert got is t["out"] and bool((got == 1).all())
    assert (k_out is t["out"]) == (which != "out")


def test_all_gather_lastdim_add_still_refuses_an_out_aliasing_an_addend():
    ca = _ca(_ops_all_gather_lastdim_add=recorder())
    x, b = values(4, 64), values(4, 128)
    with pytest.raises(AssertionError, match="aliasing"):
        ca.all_gather_lastdim_add(x, b, out=b)


@needs_flydsl
def test_fly_oneshot_takes_an_unaligned_input_and_copies_it():
    from aiter.ops.flydsl import allreduce_policy as P

    engine = SimpleNamespace(allreduce=recorder(writes=1))
    ca = _ca(_fly_oneshot=engine, _fly_window=P.Window(0, 1 << 20))
    ca.should_custom_ar = lambda inp: True
    ca.select_lamport_ar = lambda inp: None
    x = values(8, 64, seed=6)
    for inp in (x, off(x)):
        assert ca._should_fly_oneshot(inp, True, False)
        out = ca.custom_all_reduce(inp)
        got_inp, got_out = engine.allreduce.calls[-1]
        assert aligned(got_inp) and torch.equal(got_inp, inp)
        assert (got_inp is inp) == aligned(inp)
        assert got_out is out and aligned(out)


@needs_flydsl
@pytest.mark.parametrize("which", ["inp", "out"])
def test_fly_quick_reduce_takes_unaligned_tensors(which):
    eng = SimpleNamespace(allreduce=recorder(writes=1))
    fly = fb.FlyDSLQuickAllReduce.__new__(fb.FlyDSLQuickAllReduce)
    fly.disabled = False
    fly.device = CPU
    fly.select = lambda nbytes: "mesh"
    fly.engines = {"mesh": eng}
    x = values(8, 64, seed=7)
    out = torch.zeros_like(x)
    if which == "inp":
        x = off(x)
    else:
        out = off(out)
    assert fly.should_fly_ar(x)
    got = fly.fly_ar(x, out=out)
    k_inp, k_out = eng.allreduce.calls[-1]
    assert aligned(k_inp) and torch.equal(k_inp, x) and aligned(k_out)
    assert got is out and bool((out == 1).all())


@needs_flydsl
@pytest.mark.parametrize("which", ["inp", "residual", "weight", "out", "res_out"])
def test_fly_fused_ar_rms_takes_unaligned_tensors(which):
    rows, hidden = 4, 64
    eng = Mock()
    eng.supports_hidden.return_value = True
    eng.pads_hidden.side_effect = lambda h: h

    def allreduce_rmsnorm(inp, residual, weight, eps, *, out, residual_out):
        out = torch.empty_like(inp) if out is None else out
        residual_out = torch.empty_like(inp) if residual_out is None else residual_out
        out.fill_(1)
        residual_out.fill_(2)
        return out, residual_out

    eng.allreduce_rmsnorm.side_effect = allreduce_rmsnorm
    rms = fb.FlyDSLAllReduceRMSNorm.__new__(fb.FlyDSLAllReduceRMSNorm)
    rms.disabled = False
    rms.device = CPU
    rms.family_for = lambda nbytes: "oneshot"
    rms._engines = {"oneshot": eng}
    rms._failed = set()
    rms._capture_blocked = lambda family, hidden: False
    # the vote of a width's first call: every rank must get here
    rms._prepare = Mock(return_value=True)
    t = {
        "inp": values(rows, hidden, seed=8),
        "residual": values(rows, hidden, seed=9),
        "weight": values(hidden, seed=10),
        "out": torch.zeros(rows, hidden, dtype=torch.bfloat16),
        "res_out": torch.zeros(rows, hidden, dtype=torch.bfloat16),
    }
    t[which] = off(t[which])
    assert rms.should_fly_fused_ar_rms(t["inp"], t["residual"], t["weight"])
    assert rms._prepare.called
    out, res_out = rms.fly_fused_ar_rms(
        t["inp"], t["residual"], t["weight"], 1e-6, out=t["out"], res_out=t["res_out"]
    )
    args, kwargs = eng.allreduce_rmsnorm.call_args
    for name, k in zip(("inp", "residual", "weight"), args[:3]):
        assert aligned(k) and torch.equal(k, t[name]), name
    assert aligned(kwargs["out"]) and aligned(kwargs["residual_out"])
    assert out is t["out"] and bool((out == 1).all())
    assert res_out is t["res_out"] and bool((res_out == 2).all())


CURRENT = SimpleNamespace(cuda_stream="current")
DEFAULT = SimpleNamespace(cuda_stream=0)


class TorchStream:
    """Stands in for torch.cuda.Stream, which needs a GPU."""

    cuda_stream = 55


def _pull_engine(monkeypatch):
    """A PullAllReduceRMSNorm inside a registered capture, on CPU tensors, with
    a launch that records its tensors and stream and fills out with 1,
    residual_out with 2. Streams are stand-ins: ``eng.streams`` holds the
    stream of each open ``torch.cuda.stream`` context, and ``eng.on_exit`` runs
    as one closes."""
    from aiter.ops.flydsl import pull_allreduce_rmsnorm as pull

    eng = pull.PullAllReduceRMSNorm.__new__(pull.PullAllReduceRMSNorm)
    eng._capturing = True
    eng._inputs = []
    eng._device_index = None  # a CPU tensor's device index
    eng.max_rows = 64
    eng.window = SimpleNamespace(contains=lambda nbytes: True)
    eng.mxfp8_enabled = True
    eng._launcher = lambda rows, mxfp8=False: (None, 0, 0)
    eng.rung = lambda rows: SimpleNamespace(kernel="pull")
    eng.launches = []
    eng.streams = []
    eng.on_exit = lambda: None

    def launch(inp, residual_in, weight, eps, out, residual_out, stream, scales=None):
        eng.launches.append((inp, residual_in, weight, out, residual_out, stream))
        out.fill_(1)
        residual_out.fill_(2)

    @contextlib.contextmanager
    def on_stream(s):
        eng.streams.append(s)
        try:
            yield
        finally:
            eng.on_exit()
            eng.streams.pop()

    eng._launch = launch
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: CURRENT)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: DEFAULT)
    monkeypatch.setattr(torch.cuda, "Stream", TorchStream)
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda h, device=None: SimpleNamespace(cuda_stream=h),
    )
    monkeypatch.setattr(pull, "launcher_loaded", lambda launch: True)
    return eng, pull.HIDDEN


@needs_flydsl
@pytest.mark.parametrize("which", ["inp", "residual", "weight", "out", "res_out"])
def test_pull_rms_takes_unaligned_tensors(which, monkeypatch):
    # every rank must record the same captured calls: a rank that declined
    # one would fail the count check at capture exit on every rank
    eng, hidden = _pull_engine(monkeypatch)
    rows = 8
    t = {
        "inp": values(rows, hidden, seed=11),
        "residual": values(rows, hidden, seed=12),
        "weight": values(hidden, seed=13),
        "out": torch.zeros(rows, hidden, dtype=torch.bfloat16),
        "res_out": torch.zeros(rows, hidden, dtype=torch.bfloat16),
    }
    t[which] = off(t[which])
    args = (t["inp"], t["residual"], t["weight"])
    assert eng.accepts(*args, t["out"], t["res_out"])
    out, res_out = eng.allreduce_rmsnorm(
        *args, 1e-6, out=t["out"], residual_out=t["res_out"]
    )
    k = eng.launches[-1]
    for name, got in zip(("inp", "residual", "weight"), k[:3]):
        assert aligned(got) and torch.equal(got, t[name]), name
    assert aligned(k[3]) and aligned(k[4])
    assert out is t["out"] and bool((out == 1).all())
    assert res_out is t["res_out"] and bool((res_out == 2).all())


@needs_flydsl
@pytest.mark.parametrize("which", ["inp", "residual", "weight"])
def test_pull_rms_mxfp8_takes_unaligned_operands(which, monkeypatch):
    eng, hidden = _pull_engine(monkeypatch)
    rows = 8
    t = {
        "inp": values(rows, hidden, seed=14),
        "residual": values(rows, hidden, seed=15),
        "weight": values(hidden, seed=16),
    }
    t[which] = off(t[which])
    args = (t["inp"], t["residual"], t["weight"])
    assert eng.accepts(*args, mxfp8=True)
    eng.allreduce_rmsnorm_mxfp8(*args, 1e-6)
    for name, got in zip(("inp", "residual", "weight"), eng.launches[-1][:3]):
        assert aligned(got) and torch.equal(got, t[name]), name


STREAM_KINDS = [
    "None",
    "int",
    "int 0",
    "torch stream",
    "object",
    "Stream(int)",
    "Stream(None)",
    "Stream(torch stream)",
]


@needs_flydsl
@pytest.mark.parametrize("entry", ["bf16", "mxfp8"])
@pytest.mark.parametrize("given", STREAM_KINDS)
def test_pull_rms_copies_on_the_launch_stream(entry, given, monkeypatch):
    # The kernel reads and writes the caller's tensors in its launch stream's
    # order. The copies must keep that order, so they run on the launch stream,
    # not on the current one. One case per kind of stream argument: None is the
    # current stream, a handle of 0 (or a Stream of None) the default stream.
    from flydsl.expr.typing import Stream

    from aiter.ops.flydsl import pull_allreduce_rmsnorm as pull

    eng, hidden = _pull_engine(monkeypatch)
    side = TorchStream()
    # (the stream argument, the launch stream: an object, or a handle)
    stream, want = {
        "None": (None, CURRENT),
        "int": (77, 77),
        "int 0": (0, DEFAULT),
        "torch stream": (side, side),
        "object": (SimpleNamespace(cuda_stream=77), 77),
        "Stream(int)": (Stream(77), 77),
        "Stream(None)": (Stream(None), DEFAULT),
        "Stream(torch stream)": (Stream(side), side),
    }[given]
    copied_on = []

    def recording(real):
        def helper(t):
            copied_on.append(eng.streams[-1] if eng.streams else None)
            return real(t)

        return helper

    monkeypatch.setattr(pull, "aligned_payload", recording(pull.aligned_payload))
    monkeypatch.setattr(
        pull, "aligned_destination", recording(pull.aligned_destination)
    )
    rows = 8
    inp, res = (off(values(rows, hidden, seed=s)) for s in (31, 32))
    w = off(values(hidden, seed=33))
    if entry == "bf16":
        out, res_out = (
            off(torch.zeros(rows, hidden, dtype=torch.bfloat16)) for _ in "ab"
        )
        copied_back = []
        eng.on_exit = lambda: copied_back.append(
            bool((out == 1).all()) and bool((res_out == 2).all())
        )
        eng.allreduce_rmsnorm(
            inp, res, w, 1e-6, out=out, residual_out=res_out, stream=stream
        )
        assert copied_back == [True]  # before the launch stream's context closed
    else:
        eng.allreduce_rmsnorm_mxfp8(inp, res, w, 1e-6, stream=stream)
    launched_on = eng.launches[-1][5]
    if isinstance(want, int):
        assert launched_on.cuda_stream == want
    else:
        assert launched_on is want
    assert copied_on and all(s is launched_on for s in copied_on), copied_on


@needs_flydsl
def test_pull_export_failure_raises_on_every_rank(monkeypatch):
    # Rank 0's input is aligned and sits in memory that cannot be IPC-exported
    # (allocated while expandable_segments were on); rank 1's view of it is 2
    # bytes off, so rank 1 records its copy, which can be exported. At capture
    # exit every rank must raise: a rank that raised alone would leave its
    # peers waiting in the exchange. Every rank must also drop the capture's
    # rows, so that a retry with exportable inputs registers.
    import threading

    from aiter.ops.flydsl import pull_allreduce_rmsnorm as pull

    rows, hidden = 8, pull.HIDDEN
    buf = torch.zeros(rows * hidden + 8, dtype=torch.bfloat16)
    lo, hi = buf.data_ptr(), buf.data_ptr() + buf.numel() * buf.element_size()

    def export(ptr):  # as _IpcRegistry.export does when hipIpcGetMemHandle fails
        if lo <= ptr < hi:
            raise RuntimeError("hipIpcGetMemHandle failed: invalid argument")
        return ptr, bytes(64)

    barrier, sent = threading.Barrier(2, timeout=2), [None, None]

    def gather(group, data):  # an all-gather of two ranks; the group is the rank
        sent[group] = data
        barrier.wait()
        got = list(sent)
        barrier.wait()
        return got

    monkeypatch.setattr(
        pull.IpcHeap, "gather_object_list_via_broadcast", staticmethod(gather)
    )
    res, w = values(rows, hidden, seed=41), values(hidden, seed=42)
    engines = []
    for rank in (0, 1):
        eng, _ = _pull_engine(monkeypatch)
        eng.rank = eng.group = rank
        eng._filled = 0
        eng._registry = SimpleNamespace(export=export, open=lambda handle: 0)
        x = buf[rank : rank + rows * hidden].view(rows, hidden)
        assert aligned(x) == (rank == 0)
        eng.allreduce_rmsnorm(x, res, w, 1e-6)
        eng.device = CPU
        eng._table = torch.zeros((4, pull.WORLD), dtype=torch.int64)
        engines.append(eng)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    outcome = [None, None]

    def capture(rank, x):
        try:
            with engines[rank].capture():
                engines[rank]._inputs.append(x.data_ptr())  # what _launch records
            outcome[rank] = "registered"
        except threading.BrokenBarrierError:  # a RuntimeError: caught first
            outcome[rank] = "waited for a peer"
        except RuntimeError:
            outcome[rank] = "raised"

    def capture_on_both(inputs):
        threads = [
            threading.Thread(target=capture, args=(r, x)) for r, x in enumerate(inputs)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return outcome

    captured = [eng.launches[-1][0] for eng in engines]
    assert capture_on_both(captured) == ["raised", "raised"]
    assert [eng._inputs for eng in engines] == [[], []]
    exportable = [torch.zeros(rows, hidden, dtype=torch.bfloat16) for _ in engines]
    assert capture_on_both(exportable) == ["registered", "registered"]
    assert [eng._filled for eng in engines] == [1, 1]


@needs_flydsl
@pytest.mark.parametrize("layout", ["aligned", "off"])
def test_fly_quick_reduce_refuses_an_out_over_inp_on_every_layout(layout):
    # An aligned rank's engine checks the caller's tensors. An unaligned rank's
    # engine gets copies, which never overlap, so the dispatcher must check the
    # caller's tensors: both ranks refuse alike.
    launches = []

    def allreduce(inp, out):
        fb.check_disjoint(inp, out, owner="engine")  # as check_payload does
        launches.append((inp, out))

    fly = fb.FlyDSLQuickAllReduce.__new__(fb.FlyDSLQuickAllReduce)
    fly.select = lambda nbytes: "mesh"
    fly.engines = {"mesh": SimpleNamespace(allreduce=allreduce)}
    x = values(8, 64, seed=17)
    if layout == "off":
        x = off(x)
    with pytest.raises(ValueError, match="non-overlapping"):
        fly.fly_ar(x, out=x)
    assert not launches


@needs_flydsl
@pytest.mark.parametrize("layout", ["aligned", "off"])
def test_fly_fused_ar_rms_checks_destinations_on_the_callers_tensors(layout):
    # as the quick reduce test above: the engine checks what it gets, so the
    # dispatcher checks the caller's tensors when it copies
    rows, hidden = 4, 64
    launches = []

    def allreduce_rmsnorm(inp, residual, weight, eps, *, out, residual_out):
        fb.check_fused_aliasing(inp, residual, out, residual_out, inp.numel() * 2)
        out = torch.empty_like(inp) if out is None else out
        residual_out = torch.empty_like(inp) if residual_out is None else residual_out
        launches.append((inp, residual, weight, out, residual_out))
        out.fill_(1)
        residual_out.fill_(2)
        return out, residual_out

    rms = fb.FlyDSLAllReduceRMSNorm.__new__(fb.FlyDSLAllReduceRMSNorm)
    rms.family_for = lambda nbytes: "oneshot"
    rms._engines = {"oneshot": SimpleNamespace(allreduce_rmsnorm=allreduce_rmsnorm)}
    rms._prepare = Mock(return_value=True)
    inp, residual = values(rows, hidden, seed=18), values(rows, hidden, seed=19)
    weight = values(hidden, seed=20)
    if layout == "off":
        inp, residual = off(inp), off(residual)
    # out over inp: refused on every layout, before any launch
    with pytest.raises(ValueError, match="out overlaps inp"):
        rms.fly_fused_ar_rms(inp, residual, weight, 1e-6, out=inp)
    assert not launches
    # res_out is residual (in place): allowed on every layout
    _, res_out = rms.fly_fused_ar_rms(inp, residual, weight, 1e-6, res_out=residual)
    assert res_out is residual and bool((residual == 2).all())


def strided(layout, *shape):
    """A zeroed bf16 view of *shape* (1 or 2 dims) that is not contiguous, and
    not dense (empty_like of it is contiguous); aligned or 2 bytes off."""
    if len(shape) == 1:
        base = torch.zeros(2 * shape[0] + 1, dtype=torch.bfloat16)
        t = base[1::2] if layout == "off" else base[: 2 * shape[0] : 2]
    else:
        rows, cols = shape
        base = torch.zeros(rows, cols + 1, dtype=torch.bfloat16)
        t = base[:, 1:] if layout == "off" else base[:, :cols]
    assert aligned(t) == (layout == "aligned") and not t.is_contiguous()
    return t


@needs_flydsl
@pytest.mark.parametrize("layout", ["aligned", "off"])
@pytest.mark.parametrize("which", ["inp", "out"])
def test_fly_quick_reduce_refuses_a_noncontiguous_tensor_on_every_layout(which, layout):
    # An unaligned tensor's copy is contiguous: the dispatcher must check the
    # caller's tensor, as the engine does on an aligned rank.
    launches = []

    def allreduce(inp, out):
        if not inp.is_contiguous() or not out.is_contiguous():  # as check_payload
            raise ValueError("engine requires contiguous input/output")
        launches.append((inp, out))

    fly = fb.FlyDSLQuickAllReduce.__new__(fb.FlyDSLQuickAllReduce)
    fly.select = lambda nbytes: "mesh"
    fly.engines = {"mesh": SimpleNamespace(allreduce=allreduce)}
    t = {"inp": values(8, 64, seed=21), "out": torch.zeros(8, 64, dtype=torch.bfloat16)}
    t[which] = strided(layout, 8, 64)
    with pytest.raises(ValueError, match="contiguous"):
        fly.fly_ar(t["inp"], out=t["out"])
    assert not launches


@needs_flydsl
@pytest.mark.parametrize("layout", ["aligned", "off"])
@pytest.mark.parametrize("which", ["inp", "residual", "weight", "out", "res_out"])
def test_fly_fused_ar_rms_refuses_a_noncontiguous_tensor_on_every_layout(which, layout):
    # as the quick reduce test above, for each tensor of the fused path
    rows, hidden = 8, 64
    launches = []

    def allreduce_rmsnorm(inp, residual, weight, eps, *, out, residual_out):
        for name, t in (
            ("inp", inp),
            ("residual_in", residual),
            ("weight", weight),
            ("out", out),
            ("residual_out", residual_out),
        ):
            if t is not None and not t.is_contiguous():  # as the engines do
                raise ValueError(f"{name} must be contiguous")
        launches.append((inp, residual, weight, out, residual_out))
        out = torch.empty_like(inp) if out is None else out
        residual_out = torch.empty_like(inp) if residual_out is None else residual_out
        return out, residual_out

    rms = fb.FlyDSLAllReduceRMSNorm.__new__(fb.FlyDSLAllReduceRMSNorm)
    rms.family_for = lambda nbytes: "oneshot"
    rms._engines = {"oneshot": SimpleNamespace(allreduce_rmsnorm=allreduce_rmsnorm)}
    rms._prepare = Mock(return_value=True)
    t = {
        "inp": values(rows, hidden, seed=22),
        "residual": values(rows, hidden, seed=23),
        "weight": values(hidden, seed=24),
        "out": None,
        "res_out": None,
    }
    t[which] = strided(layout, *((hidden,) if which == "weight" else (rows, hidden)))
    with pytest.raises(ValueError, match="must be contiguous"):
        rms.fly_fused_ar_rms(
            t["inp"],
            t["residual"],
            t["weight"],
            1e-6,
            out=t["out"],
            res_out=t["res_out"],
        )
    assert not launches


@pytest.mark.parametrize("layout", ["aligned", "off"])
@pytest.mark.parametrize("which", ["inp", "scales"])
def test_captured_all_to_all_copies_an_unaligned_input(which, layout, monkeypatch):
    # (ptr, inp, out, pool, pool_bytes, stage, gather_last, blocks, scales, ...)
    op = recorder()
    monkeypatch.setattr(car, "a2a_op", op)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    registered = []
    ca = _ca(
        _is_gfx1250=False,
        _use_vmm=False,
        _use_symm_mem=False,
        _IS_CAPTURING=True,
        _register_for_capturing=True,
    )
    ca._capture_registered = lambda t: registered.append(t) or True
    x = values(4, 64, seed=21)
    if which == "inp":
        x = off(x) if layout == "off" else x
        ca.custom_all_to_all(x)
        assert registered[-1] is x  # the export check reads the caller's tensor
    else:  # fp32 scales in rows of 16 bytes; "off" is 4 bytes off
        s = torch.randn(4, 4, generator=torch.Generator().manual_seed(22))
        s = off(s) if layout == "off" else s
        ca.custom_all_to_all(x, scales=s)
        got_s = op.calls[-1][8].view(torch.float32).view(s.shape)
        assert aligned(got_s) and torch.equal(got_s, s)
        assert registered[-2] is x and registered[-1] is s  # the caller's tensors
    got = op.calls[-1][1].view(torch.bfloat16).view(x.shape)
    assert aligned(got) and torch.equal(got, x)
    assert op.calls[-1][5] is False  # read in place, not staged


@pytest.mark.parametrize("route", ["a2a", "a2a scales", "ag_add"])
def test_capture_export_check_raises_on_every_rank(route, monkeypatch):
    # The captured input (for "a2a scales", the scales) sits in memory that
    # cannot be IPC-exported (allocated while expandable_segments were on, issue
    # #4174); rank 1's view of it is one element off. A copy made in the capture
    # can be exported, so a check of the copy would pass on rank 1 and raise on
    # rank 0 alone, and rank 1 would wait for it at the capture's flush. Each
    # rank is a stub on CPU.
    rows, cols = 4, 64
    dtype, width = (
        (torch.float32, 4) if route == "a2a scales" else (torch.bfloat16, cols)
    )
    buf = torch.zeros(rows * width + 8, dtype=dtype)
    lo, hi = buf.data_ptr(), buf.data_ptr() + buf.numel() * buf.element_size()
    monkeypatch.setattr(car, "_ipc_exportable", lambda ptr: not lo <= ptr < hi)
    monkeypatch.setattr(car, "a2a_op", recorder())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for rank in (0, 1):
        ca = _ca(
            _is_gfx1250=False,
            _use_vmm=False,
            _use_symm_mem=False,
            _IS_CAPTURING=True,
            _register_for_capturing=True,
            _ops_all_gather_lastdim_add=recorder(),
        )
        x = buf[rank : rank + rows * width].view(rows, width)
        assert aligned(x) == (rank == 0)
        with pytest.raises(RuntimeError, match="cannot be IPC-exported"):
            if route == "a2a":
                ca.custom_all_to_all(x)
            elif route == "a2a scales":
                inp = torch.zeros(rows, cols, dtype=torch.bfloat16)  # exportable
                ca.custom_all_to_all(inp, scales=x)
            else:
                add_b = torch.zeros(rows, cols * ca.world_size, dtype=torch.bfloat16)
                ca.all_gather_lastdim_add(x, add_b)
