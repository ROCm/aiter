# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Direct eager calls of ``torch_compile_guard(direct_eager=True)`` ops.

Such an op runs its body without the torch.ops dispatch only where the dispatch
would just hand the body the call's arguments, and then hands them over bound
as the dispatch binds them. The bind generated for the op decides; each of
its terms has a case here that fails when the term is removed. The path a call
took is read from the profiler: both paths record an event of the op's name,
and a direct call's carries the keyword input ``direct_eager``. The ops are
toys on CPU tensors, so no GPU kernel runs. Run as a script, the file runs its
cases through pytest.
"""

import enum
import functools
import inspect
import sys

import pytest

torch = pytest.importorskip("torch")

from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

from aiter import plugin
from aiter.jit.utils import torch_guard
from aiter.jit.utils.torch_guard import (
    calling_eager_bodies_directly,
    direct_eager_custom_op,
    is_direct_call_event,
    torch_compile_guard,
)

if __name__ == "__main__":
    # Ahead of the registrations below: pytest imports this file again, and
    # torch_compile_guard does not register an op name a second time.
    sys.exit(pytest.main(["-q", __file__]))

SEEN = {}


def _probe_fake(x, w=None, f=1.0, i=0, b=False, d=None):
    return torch.empty_like(x)


# A fake of its own, so a call that reached the fake leaves SEEN empty.
@torch_compile_guard(gen_fake=_probe_fake, direct_eager=True)
def _direct_probe(
    x: torch.Tensor,
    w: torch.Tensor | None = None,
    f: float = 1.0,
    i: int = 0,
    b: bool = False,
    d: torch.dtype | None = None,
) -> torch.Tensor:
    SEEN.update(f=f, i=i, b=b, d=d)
    return x * f if w is None else x * w * f


@torch_compile_guard()
def _direct_off_probe(x: torch.Tensor) -> torch.Tensor:
    return x + 1


def _bound_stub(x: torch.Tensor, k: int = 1) -> torch.Tensor: ...


# The shape compile_ops gives a bound C++ entry: the schema comes from the stub.
@torch_compile_guard(calling_func_=_bound_stub, direct_eager=True)
def _direct_bound_probe(x, k=1):
    return x * k


@functools.cache
def _routed_probe():
    """A routed probe op, registered on first use: a route registered while this
    module imports would join the routes plugin._reset_for_testing keeps for
    the rest of the session."""

    @torch_compile_guard(direct_eager=True)
    @plugin.route(op="_direct_routed_probe")
    def _direct_routed_probe(x: torch.Tensor) -> torch.Tensor:
        return x + 2

    return _direct_routed_probe


CALLS = []


def _recording_body(*args, **kwargs):
    CALLS.append((args, kwargs))
    return (args[0] if args else kwargs["x"]) * 1


# A body that records how it is called; its schema comes from __signature__.
_P = inspect.Parameter
_recording_body.__name__ = _recording_body.__qualname__ = "_direct_args_probe"
_recording_body.__signature__ = inspect.Signature(
    [
        _P("x", _P.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor),
        _P("w", _P.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor | None, default=None),
        _P("f", _P.POSITIONAL_OR_KEYWORD, annotation=float, default=1.0),
        _P("i", _P.POSITIONAL_OR_KEYWORD, annotation=int, default=0),
        _P("k", _P.KEYWORD_ONLY, annotation=int, default=3),
    ],
    return_annotation=torch.Tensor,
)
_args_probe = torch_compile_guard(direct_eager=True)(_recording_body)

PROBES = ("aiter::_direct_probe", "aiter::_direct_off_probe")
PROBES += ("aiter::_direct_bound_probe", "aiter::_direct_routed_probe")
PROBES += ("aiter::_direct_args_probe", "aiter::_direct_mutable_custom_probe")


@direct_eager_custom_op(
    "aiter::_direct_mutable_custom_probe", mutates_args=("out", "lse")
)
def _direct_mutable_custom_probe(
    x: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
) -> None:
    # Write through .data to mimic a raw C++/HIP kernel that does not itself
    # bump autograd's version counter. No default on lse (matching _launch_op):
    # PyTorch 2.11's ADInplaceOrView wrapper indexes mutated_idxs into positional
    # args after default stripping and raises IndexError when a trailing mutated
    # arg equals its default.
    out.data.copy_(x)
    if lse is not None:
        lse.data.fill_(1.0)


def _dispatches(fn):
    """``fn()``'s result, and how many times the dispatcher ran a probe op."""
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        result = fn()
    calls = sum(e.name in PROBES and not is_direct_call_event(e) for e in prof.events())
    return result, calls


def _both_paths(fn):
    """``fn()`` dispatched and direct: for each, its result or the exception it
    raised, its count of dispatched probe calls, and the last body call that
    ``_args_probe`` recorded during it."""
    out = []
    for direct in (False, True):
        CALLS.clear()
        with calling_eager_bodies_directly(direct):
            try:
                result, calls = _dispatches(fn)
            except RuntimeError as e:
                result, calls = e, None
        out.append((result, calls, CALLS[-1] if CALLS else None))
    return out


def _decision(op, *args, **kwargs):
    """What op's bind decides for ``op(*args, **kwargs)``: the body's
    arguments, or False to dispatch (as for a call it cannot bind)."""
    try:
        return op._eager_args.bind(*args, **kwargs)
    except TypeError:
        return False


def _bind_dispatches(op, *args, **kwargs):
    """Whether op's bind leaves ``op(*args, **kwargs)`` to the dispatch."""
    return _decision(op, *args, **kwargs) is False


def _x():
    return torch.arange(4, dtype=torch.float32)


def test_a_plain_call_runs_the_body_without_dispatch():
    x = _x()
    y, calls = _dispatches(lambda: _direct_probe(x, None, 2.0))
    assert calls == 0
    assert torch.equal(y, x * 2)
    y, calls = _dispatches(lambda: _direct_bound_probe(x, 3))
    assert calls == 0
    assert torch.equal(y, x * 3)


def test_the_direct_call_profiles_as_the_op_with_its_inputs():
    x = _x()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        _direct_probe(x, None, 2.0)
        with calling_eager_bodies_directly(False):
            _direct_probe(x, None, 2.0)
    events = [e for e in prof.events() if e.name == "aiter::_direct_probe"]
    direct = [e for e in events if is_direct_call_event(e)]
    dispatched = [e for e in events if not is_direct_call_event(e)]
    assert len(direct) == 1 and len(dispatched) == 1
    if torch_guard._record_op:  # this torch records a scope's inputs
        (d,), (o,) = direct, dispatched
        assert not d.is_user_annotation and d.scope == o.scope
        assert d.input_shapes == o.input_shapes == [[4], [], [], [], [], []]
        assert d.concrete_inputs == o.concrete_inputs


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((), {"x": "x"}),  # every argument by keyword
        (("x",), {"f": 2.0}),  # a keyword for a positional parameter
        (("x", None, 2.0, 0), {}),  # a trailing default given positionally
        (("x",), {"w": None, "f": 1.0, "i": 0}),  # only defaults, by keyword
        (("x", None, 1.0, 5), {}),
        (("x",), {"k": 7}),  # a keyword-only parameter
        (("x", None, 2.0), {"k": 3}),  # a keyword-only default
        (("x", None, "1.0"), {}),  # a default's value in another float object
    ],
)
def test_the_body_gets_what_the_dispatch_hands_it(args, kwargs):
    x = _x()
    real = {"x": x, "1.0": float("1.0")}
    args = tuple(real.get(a, a) if isinstance(a, str) else a for a in args)
    kwargs = {k: real.get(v, v) if isinstance(v, str) else v for k, v in kwargs.items()}
    dispatched, direct = _both_paths(lambda: _args_probe(*args, **kwargs))
    assert (dispatched[1], direct[1]) == (1, 0)
    a0, k0 = dispatched[2]
    call = _decision(_args_probe, *args, **kwargs)
    assert call
    for a1, k1 in (direct[2], call[:2]):
        # The dispatch passes the same tensor objects and new but equal scalars.
        assert len(a0) == len(a1) and all(map(_same_value, a0, a1)), (a0, a1)
        assert k0.keys() == k1.keys()
        assert all(map(_same_value, k0.values(), k1.values()))


def _same_value(u, v):
    if isinstance(u, torch.Tensor):
        return u is v
    return type(u) is type(v) and u == v


@pytest.mark.parametrize(
    "args, kwargs",
    [
        (("x",), {"bogus": 1}),  # not a parameter
        (("x", None, 1.0, 0, 5), {}),  # too many positional arguments
        (("x",), {"x": "x"}),  # given positionally and by keyword
        ((), {}),  # x missing
        ((None,), {}),  # None for a tensor that is not optional
    ],
)
def test_a_call_the_schema_rejects_raises_as_the_dispatch_does(args, kwargs):
    x = _x()
    args = tuple(x if a == "x" else a for a in args)
    kwargs = {k: x if v == "x" else v for k, v in kwargs.items()}
    assert _bind_dispatches(_args_probe, *args, **kwargs)
    (e0, _, _), (e1, _, _) = _both_paths(lambda: _args_probe(*args, **kwargs))
    assert isinstance(e0, RuntimeError) and isinstance(e1, RuntimeError)
    assert str(e0) == str(e1)


def test_an_op_that_does_not_opt_in_dispatches():
    _, calls = _dispatches(lambda: _direct_off_probe(_x()))
    assert calls == 1


def test_the_switch_turns_the_direct_call_off():
    with calling_eager_bodies_directly(False):
        _, calls = _dispatches(lambda: _direct_probe(_x()))
    assert calls == 1
    assert torch_guard._eager_direct  # the block restores the switch


def test_torch_guard_is_one_module():
    """jit/core.py imports torch_guard by its top-level name (its directory is
    on sys.path) and the op modules by its package name; both get this module,
    so the switch reaches the ops compile_ops registers too."""
    pytest.importorskip("aiter.jit.core")  # a stub without AITER's JIT has none
    assert sys.modules["torch_guard"] is torch_guard


def test_torch_compile_records_the_op():
    targets = []

    def backend(gm, example_inputs):
        targets.extend(str(node.target) for node in gm.graph.nodes)
        return gm.forward

    torch._dynamo.reset()
    x = _x()
    y = torch.compile(lambda t: _direct_probe(t, None, 2.0), backend=backend)(x)
    assert torch.equal(y, x * 2)
    assert "aiter._direct_probe" in targets


def test_switching_after_compile_does_not_recompile():
    torch._dynamo.reset()
    compiled = torch.compile(lambda t: _direct_probe(t), backend="eager")
    compiled(_x())
    with (
        calling_eager_bodies_directly(not torch_guard._eager_direct),
        torch._dynamo.config.patch(error_on_recompile=True),
    ):
        compiled(_x())


def test_a_dispatch_mode_sees_the_op():
    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    x = _x()
    with Record():
        undecided = _bind_dispatches(_direct_probe, x)
        _direct_probe(x)
    assert undecided and "aiter._direct_probe.default" in seen


def test_a_torch_function_mode_keeps_the_dispatch():
    class Passthrough(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    x = _x()
    with Passthrough():
        undecided = _bind_dispatches(_direct_probe, x)
        _, calls = _dispatches(lambda: _direct_probe(x))
    assert undecided and calls == 1


def test_fake_tensors_reach_the_fake():
    SEEN.clear()
    with FakeTensorMode():
        fake = torch.empty(4)
        assert _bind_dispatches(_direct_probe, fake)
        y = _direct_probe(fake)
    assert isinstance(y, FakeTensor) and not SEEN
    # Outside their mode too: a FakeTensor overrides __torch_dispatch__.
    assert _bind_dispatches(_direct_probe, y)
    y = _direct_probe(y)
    assert isinstance(y, FakeTensor) and not SEEN


def test_a_meta_tensor_reaches_the_fake():
    SEEN.clear()
    meta = torch.empty(4, device="meta")
    assert _bind_dispatches(_direct_probe, meta)
    y, calls = _dispatches(lambda: _direct_probe(meta))
    assert calls == 1 and y.is_meta and not SEEN


def test_a_tensor_with_its_own_torch_function_keeps_the_dispatch():
    class Logged(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs or {})

    logged = _x().as_subclass(Logged)
    assert _bind_dispatches(_direct_probe, logged)
    _, calls = _dispatches(lambda: _direct_probe(logged))
    assert calls == 1


def test_vmap_keeps_the_dispatch():
    seen = []
    torch.vmap(lambda t: seen.append(_bind_dispatches(_direct_probe, t)) or t)(
        torch.ones(2, 3)
    )
    assert seen == [True]


def test_jit_trace_records_the_op():
    seen = []

    def traced_fn(t):
        # The trace check also runs the function eagerly afterwards.
        if torch.jit.is_tracing():
            seen.append(_bind_dispatches(_direct_probe, t, None, 2.0))
        return _direct_probe(t, None, 2.0)

    traced = torch.jit.trace(traced_fn, (_x(),))
    assert seen and all(seen)
    assert "aiter::_direct_probe" in str(traced.graph)


def test_autograd_keeps_the_dispatch_unless_grad_is_off():
    w = torch.nn.Parameter(torch.ones(4))
    assert _bind_dispatches(_direct_probe, _x(), w)
    _, calls = _dispatches(lambda: _direct_probe(_x(), w))
    assert calls == 1
    for off in (torch.no_grad, torch.inference_mode):
        with off():
            call = _decision(_direct_probe, _x(), w)
            _, calls = _dispatches(lambda: _direct_probe(_x(), w))
        assert call and calls == 0


class _Tile(enum.IntEnum):
    M32 = 32


@pytest.mark.parametrize(
    "name, value, arrives_as",
    [
        ("f", 2, float),  # an int for a float
        ("f", torch.tensor(0.5), float),  # a one-element tensor
        ("i", _Tile.M32, int),  # an IntEnum
        ("i", True, int),  # a bool for an int
        ("b", 1, bool),  # an int for a bool
        ("d", 5, torch.dtype),  # an int for a ScalarType
        ("i", 2.0, None),  # a float for an int: rejected
    ],
)
def test_a_scalar_dispatch_would_convert_keeps_the_dispatch(name, value, arrives_as):
    SEEN.clear()
    order = ("x", "w", "f", "i", "b", "d")
    call = [_x(), None, 1.0, 0, False, None]
    call[order.index(name)] = value
    assert _bind_dispatches(_direct_probe, _x(), **{name: value})
    assert _bind_dispatches(_direct_probe, *call)
    if arrives_as is None:
        with pytest.raises(RuntimeError):
            _direct_probe(_x(), **{name: value})
        return
    _, calls = _dispatches(lambda: _direct_probe(_x(), **{name: value}))
    assert calls == 1 and type(SEEN[name]) is arrives_as
    # Positionally too: the call binds its arguments by the signature.
    _, calls = _dispatches(lambda: _direct_probe(*call))
    assert calls == 1 and type(SEEN[name]) is arrives_as


def test_exact_scalars_reach_the_body_unchanged():
    SEEN.clear()
    call = {"f": 1.5, "i": 2, "b": True, "d": torch.bfloat16}
    x = _x()
    decided = _decision(_direct_probe, x, **call)
    assert decided and decided[0] == (x, None, 1.5, 2, True, torch.bfloat16)
    _, calls = _dispatches(lambda: _direct_probe(x, **call))
    assert calls == 0
    assert {k: (type(v), v) for k, v in SEEN.items()} == {
        k: (type(v), v) for k, v in call.items()
    }


def test_the_bind_classifies_a_tensor_type_it_has_not_seen():
    w = torch.nn.Parameter(torch.ones(4), requires_grad=False)
    with FakeTensorMode():
        fake = torch.empty(4)
    for t, plain in ((w, True), (fake, False)):
        torch_guard._plain_tensor_types.pop(type(t), None)
        assert bool(_decision(_direct_probe, _x(), t)) is plain, type(t)
        assert torch_guard._plain_tensor_types[type(t)] is plain, type(t)
    _, calls = _dispatches(lambda: _direct_probe(_x(), w))
    assert calls == 0


def test_the_bind_follows_the_schema():
    x = _x()
    assert _direct_probe._eager_args.name == "aiter::_direct_probe"
    # Every parameter in schema order, defaults filled in, as the dispatcher
    # records the call; the scalars' exact types have their own cases above.
    call = _decision(_direct_probe, x, d=torch.float16)
    assert call[2] == (x, None, 1.0, 0, False, torch.float16)
    # x and the optional w are the tensors: a number in their place dispatches.
    assert _bind_dispatches(_direct_probe, 1.0)
    assert _bind_dispatches(_direct_probe, x, 1.0)
    # A bound entry's parameters come from its stub's signature.
    assert _decision(_direct_bound_probe, x, k=3)[2] == (x, 3)
    # k is keyword-only and four parameters come before it.
    assert _bind_dispatches(_args_probe, x, None, 1.0, 0, 5)
    assert _decision(_args_probe, x, None, 1.0, 0, k=5)[:2] == ((x,), {"k": 5})
    # Built only for an op that opts in: it costs time at import.
    assert _direct_off_probe._eager_args is None


@pytest.mark.parametrize("direct", [False, True])
def test_direct_eager_custom_op_bumps_mutated_arg_versions(direct):
    x = _x()
    out = torch.ones(4)
    lse = torch.ones(4)
    with calling_eager_bodies_directly(direct):
        _, calls = _dispatches(lambda: _direct_mutable_custom_probe(x, out, None))
        assert calls == (0 if direct else 1)
        assert out._version == 1 and lse._version == 0
        _direct_mutable_custom_probe(x, out, lse)
        assert out._version == 2 and lse._version == 1

    # A non-grad tensor saved by autograd must still raise on backward when a
    # mutable direct-eager custom_op overwrites it (even inside no_grad).
    for ctx in (torch.enable_grad, torch.no_grad):
        w = torch.ones(4, requires_grad=True)
        saved_out = torch.ones(4)
        loss = (w * saved_out).sum()
        with calling_eager_bodies_directly(direct), ctx():
            _direct_mutable_custom_probe(x, saved_out, None)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()

    # Inference tensors have no version counter and must not fail under
    # inference_mode.
    with torch.inference_mode(), calling_eager_bodies_directly(direct):
        xi = torch.ones(4)
        oi = torch.zeros(4)
        _direct_mutable_custom_probe(xi, oi, None)
        assert torch.equal(oi, xi)


@pytest.fixture
def provider():
    """A provider that serves _direct_routed_probe with -1s while ``serve``,
    and the probe, routed only while the fixture lasts."""

    class Provider:
        name = "eager-direct-test"
        api_versions = (plugin.API_VERSION,)
        op_versions = ("_direct_routed_probe",)
        serve = True

        def select(self, op, args, kwargs):
            if not self.serve:
                return None
            return plugin.KernelCandidate(
                provider=self.name,
                kernel_id="minus-ones",
                artifact_digest="sha256:0",
                run=lambda x: torch.full_like(x, -1.0),
            )

    class EntryPoint:
        name = Provider.name

        def load(self):
            return instance

    instance = Provider()
    entry_points = plugin._entry_points
    plugin._entry_points = lambda: (EntryPoint(),)
    plugin._reset_for_testing()
    try:
        yield instance, _routed_probe()
    finally:
        plugin._entry_points = entry_points
        plugin._reset_for_testing()


def test_a_routed_op_decides_its_route_once_on_the_direct_call(provider):
    provider, probe = provider
    x = _x()
    plugin.configure(enable=(provider.name,), source="test_eager_direct")
    y, calls = _dispatches(lambda: probe(x))
    assert calls == 0 and bool((y == -1).all())
    assert plugin.last_decision().route == "provider"
    provider.serve = False
    y, calls = _dispatches(lambda: probe(x))
    assert calls == 0 and torch.equal(y, x + 2)
    assert plugin.last_decision().route == "native"
    plugin.configure(enable=(), source="test_eager_direct")
    y, calls = _dispatches(lambda: probe(x))
    assert calls == 0 and torch.equal(y, x + 2)
