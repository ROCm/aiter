# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The warm-up of an entry call by its call signature
(``aiter/ops/flydsl/call_warm_up.py``, ``aiter/aot/flydsl/call_replay.py``).

The unit tests need no GPU. The regression tests at the end replay the calls
the earlier, table-driven warm-up missed on a gfx950 device of 256 CUs, with
no GPU (``COMPILE_ONLY``, FakeTensors), into an empty cache, and then make
the callers' calls at a sweep of token counts: none may request an entry
that is not on disk, which is what ``AITER_FLYDSL_AOT_STRICT=1`` raises for
on a device.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import logging
import math
import os
import pathlib
import pickle
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from aiter.ops.flydsl import call_warm_up as cw  # noqa: E402

_TEST_ENTRY = "test_entry"


@pytest.fixture
def entry(monkeypatch):
    """A test entry (``tokens``: ``x`` and ``ids``) with the warm-up
    recorded instead of run."""
    monkeypatch.setitem(
        cw.ENTRIES,
        _TEST_ENTRY,
        cw.Entry(
            f"{__name__}:_plain",
            tokens=("x", "ids"),
            maybe_tokens=("scale",),
        ),
    )
    warmed = []
    monkeypatch.setattr(
        cw, "warm_up_call", lambda sig, on=False: warmed.append(sig) or "warmed up"
    )
    monkeypatch.setattr(cw, "_ACTIVE", True)
    monkeypatch.setattr(
        cw, "_device_info", lambda: (("arch", "gfx950"), ("cu_num", 256))
    )
    monkeypatch.delenv(cw.STRICT_ENV, raising=False)
    # tests/conftest.py turns the calls' warm-up off for the other tests.
    monkeypatch.delenv("AITER_FLYDSL_AOT_WARM_UP_SHAPES", raising=False)
    monkeypatch.delenv("AITER_FLYDSL_AOT_WARM_UP", raising=False)
    return warmed


def _plain(x, w, ids, scale=None, limit=None, mask=None, mode="a", handle=0):
    return x


def _sig(**bound):
    return cw.capture(_TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], bound)


def _call(m, **extra):
    bound = {
        "x": torch.empty(m, 64, dtype=torch.bfloat16),
        "w": torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn),
        "ids": torch.empty(m, 4, dtype=torch.int32),
        "scale": None,
        "limit": None,
        "mask": None,
        "mode": "a",
        "handle": 0,
    }
    bound.update(extra)
    return bound


class _Color(enum.Enum):
    RED = 1


@dataclasses.dataclass
class _Ctx:
    width: int
    table: torch.Tensor


def test_a_signature_is_every_argument_but_the_token_count(entry):
    base = _sig(**_call(5))
    assert base.m == 5
    assert base.key() == _sig(**_call(9)).key() == _sig(**_call(1)).key()
    # Every other argument is in it, also one no list names (``new``).
    w = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)
    w.is_shuffled = True
    for change in (
        {"limit": 7.0},
        {"mask": torch.empty(33, dtype=torch.int32)},
        {"mode": "b"},
        {"w": torch.empty(8, 256, 64, dtype=torch.float8_e4m3fn)},
        {"w": torch.empty(8, 128, 64, dtype=torch.bfloat16)},
        {"w": torch.empty(8, 64, 128, dtype=torch.float8_e4m3fn).transpose(1, 2)},
        {"w": w},
        {"x": torch.empty(5, 128, dtype=torch.bfloat16)[:, :64]},
        {"x": torch.empty(5 * 64 + 1, dtype=torch.bfloat16)[1:].view(5, 64)},
        {"new": 3},
        {"new": _Color.RED},
        {"new": (1, 2)},
        {"new": _Ctx(4, torch.empty(3))},
    ):
        assert _sig(**_call(5, **change)).key() != base.key(), change
    # A token-major activation scale follows M; a per-tensor one does not.
    per_token = _sig(**_call(5, scale=torch.empty(5, 1)))
    assert per_token.key() == _sig(**_call(9, scale=torch.empty(9, 1))).key()
    assert per_token.key() != _sig(**_call(5, scale=torch.empty(1))).key()


def test_a_signature_holds_nothing_that_changes_from_call_to_call(entry):
    """No address, no NaN that is unequal to itself, not the class a weight
    is passed as: the same call makes the same signature."""
    one = _sig(**_call(4, limit=float("nan")))
    two = _sig(**_call(4, limit=float("nan")))
    assert one.key() == two.key() and hash(one.key()) == hash(two.key())
    assert pickle.loads(pickle.dumps(one)).key() == one.key()
    w = torch.empty(8, 128, 64)
    frozen = torch.nn.Parameter(w, requires_grad=False)
    assert _sig(**_call(4, w=w)).key() == _sig(**_call(4, w=frozen)).key()
    # A numpy scalar is its value.
    np = pytest.importorskip("numpy")
    assert (
        _sig(**_call(4, limit=np.float32(7.0))).key()
        == _sig(**_call(4, limit=7.0)).key()
    )


def test_a_signature_leaves_out_what_no_kernel_is_picked_by(entry, monkeypatch):
    """A weight's callable attribute (vLLM's ``weight_loader``) is no layout
    tag: the call is still replayed, with the same signature. A mutable
    argument is read at every call."""
    w = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)
    tagged = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)
    tagged.weight_loader = lambda *a: None
    tagged.loader_of = threading.Lock()
    signature = _sig(**_call(3, w=tagged))
    assert all(cw._replayable(spec) for _, spec in signature.args)
    assert signature.key() == _sig(**_call(3, w=w)).key()
    sizes = [1, 2]
    first = _sig(**_call(3, new=sizes)).key()
    sizes.append(3)
    assert _sig(**_call(3, new=sizes)).key() != first
    # An argument an entry names opaque when set: no replay of that call.
    monkeypatch.setitem(
        cw.ENTRIES,
        _TEST_ENTRY,
        dataclasses.replace(cw.ENTRIES[_TEST_ENTRY], opaque_when_set=("mask",)),
    )
    assert all(cw._replayable(spec) for _, spec in _sig(**_call(3)).args)
    masked = _sig(**_call(3, mask=torch.empty(4)))
    assert not all(cw._replayable(spec) for _, spec in masked.args)


def test_a_stamp_tells_apart_what_a_log_line_does_not(entry):
    """The digest holds every field of a tensor's spec, also those its short
    form leaves out (the order of its dimensions)."""
    plain = torch.empty(8, 64, 64, dtype=torch.float8_e4m3fn)
    swapped = torch.empty(8, 64, 64, dtype=torch.float8_e4m3fn).transpose(1, 2)
    one, two = _sig(**_call(3, w=plain)), _sig(**_call(3, w=swapped))
    assert repr(dict(one.args)["w"]) == repr(dict(two.args)["w"])
    assert one.key() != two.key() and one.digest() != two.digest()
    assert one.digest() == pickle.loads(pickle.dumps(one)).digest()


def _site(fn=None):
    fn = fn or _plain
    return (_TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], cw._Binder(fn, skip_self=False))


def test_only_a_warmed_up_call_is_held_to_strict_mode(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    args = (torch.empty(3, 64), torch.empty(8, 8), torch.empty(3, 2))
    for outcome, held in (
        (aot_warm_up.WARMED_UP, True),
        (aot_warm_up.ALREADY_WARMED_UP, True),
        (aot_warm_up.SKIPPED, False),
        (aot_warm_up.FAILED, False),
        (aot_warm_up.NO_JOB, False),
        (aot_warm_up.OFF, False),
        (None, False),
    ):
        monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: outcome)
        state = cw._settle_call(_site(), args, {})
        assert (state not in (cw._NOT_WARMED_UP, cw._FAILED)) is held, outcome
        assert (state is cw._FAILED) is (outcome == aot_warm_up.FAILED)
        if held:
            assert state.entry == _TEST_ENTRY and state.m == 3
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP", "0")
    monkeypatch.setattr(cw, "capture", lambda *a: pytest.fail("captured while off"))
    assert cw._settle_call(_site(), args, {}) is cw._NOT_WARMED_UP


def test_a_call_binds_the_same_however_it_is_spelt(entry):
    binder = cw._Binder(_plain, skip_self=False)
    x, w, ids = torch.empty(3, 64), torch.empty(8, 8), torch.empty(3, 4)
    spelt = [
        binder.bind((x, w, ids), {}),
        binder.bind((x,), {"w": w, "ids": ids, "mode": "a"}),
        binder.bind((), {"x": x, "w": w, "ids": ids, "limit": None}),
    ]
    keys = {_sig(**bound).key() for bound in spelt}
    assert len(keys) == 1


def test_the_replay_remakes_the_call_at_any_token_count(entry):
    w = torch.empty(8, 64, 128, dtype=torch.float8_e4m3fn).transpose(1, 2)
    w.is_shuffled = True
    padded = torch.empty(7, 128, dtype=torch.bfloat16)[:, :64]
    signature = _sig(
        **_call(7, w=w, x=padded, mode="b", new=_Color.RED, ctx=_Ctx(2, torch.empty(3)))
    )
    call = cw.remake_call(pickle.loads(pickle.dumps(signature)), 33)
    assert call["x"].shape == (33, 64) and call["x"].stride() == (128, 1)
    assert call["ids"].shape == (33, 4) and call["ids"].is_contiguous()
    assert call["w"].shape == w.shape and call["w"].stride() == w.stride()
    assert call["w"].dtype == w.dtype and call["w"].is_shuffled is True
    assert call["mode"] == "b" and call["new"] is _Color.RED
    assert call["ctx"].width == 2 and call["ctx"].table.shape == (3,)
    assert call["mask"] is None
    assert cw.remake_call(signature, 0)["x"].shape == (0, 64)


def test_a_value_no_replay_can_remake_is_no_warm_up(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    signature = _sig(**_call(2, group=threading.Lock()))
    assert not all(cw._replayable(spec) for _, spec in signature.args)
    monkeypatch.setattr(aot_warm_up, "_replay_device", lambda what: ("gfx950", 256))
    started = []
    monkeypatch.setattr(aot_warm_up, "_run_once", lambda *a: started.append(a))
    assert cw._warm_up(cw.ENTRIES[_TEST_ENTRY], signature) == aot_warm_up.SKIPPED
    assert not started


def test_a_call_is_warmed_up_where_a_launch_misses_not_where_it_is_made(
    entry, monkeypatch
):
    """Every launch passes the wrapper: it makes no signature. The launch
    that is about to build asks for the warm-up of the call it is part of."""
    made = []
    capture = cw.capture
    monkeypatch.setattr(cw, "capture", lambda *a: made.append(1) or capture(*a))
    launches = []

    @cw.replayed_entry(_TEST_ENTRY)
    def call(x, w, ids, **kw):
        return [cw.warm_up_launch() for _ in range(launches[-1])]

    w = torch.empty(8, 8)
    # A call whose kernels are all there: nothing asked, nothing made.
    launches.append(0)
    for m in (3, 5, 64):
        call(torch.empty(m, 8), w, torch.empty(m, 2))
    assert not made and not entry and cw._local.call is None
    # A call with launches that miss: asked once, by the first of them.
    launches.append(3)
    held = call(torch.empty(5, 8), w, torch.empty(5, 2), mode="b")
    assert (len(made), len(entry)) == (1, 1) and entry[0].m == 5
    assert held[0] is held[1] is held[2] and held[0].key() == entry[0].key()
    assert dict(held[0].args)["mode"] == "b"
    # The next call asks again (`warm_up_call` settles a signature once).
    call(torch.empty(7, 8), w, torch.empty(7, 2), mode="b")
    assert (len(made), len(entry)) == (2, 2) and entry[1].key() == entry[0].key()
    # Outside any entry call a launch is part of none.
    assert cw.warm_up_launch() is None
    # A replay process (and a prebuild) notes nothing.
    monkeypatch.setattr(cw, "_ACTIVE", False)
    assert call(torch.empty(3, 8), w, torch.empty(3, 2)) == [None] * 3
    assert len(entry) == 2
    # Nor is a call torch.compile traces warmed up.
    monkeypatch.setattr(cw, "_ACTIVE", True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert call(torch.empty(3, 8), w, torch.empty(3, 2)) == [None] * 3
    assert len(entry) == 2


def test_the_outermost_entry_call_is_the_one_warmed_up(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    held = []

    @cw.replayed_entry(_TEST_ENTRY)
    def outer(x, w, ids, **kw):
        return inner(x[:2], w, ids[:2], **kw)

    @cw.replayed_entry(_TEST_ENTRY)
    def inner(x, w, ids, **kw):
        held.append(cw.warm_up_launch())
        return x

    w = torch.empty(8, 8)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert [s.m for s in entry] == [3] and held[0].m == 3
    # An entry call that is not warmed up leaves its inner entries theirs.
    seen = []

    def warm_up_call(signature, on=False):
        seen.append(signature.m)
        return aot_warm_up.SKIPPED if len(seen) == 1 else aot_warm_up.WARMED_UP

    monkeypatch.setattr(cw, "warm_up_call", warm_up_call)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert seen == [3, 2] and held[1].m == 2
    # One whose replay failed: that of the call inside it would fail too.
    del seen[:]
    monkeypatch.setattr(
        cw, "warm_up_call", lambda s, on=False: seen.append(s.m) or aot_warm_up.FAILED
    )
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert seen == [3] and held[2] is None
    del held[2]
    # A method of a warmed-up instance: the entry calls it makes come first.
    monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: "warmed up")
    method = _sig(**_call(9))
    with cw._inside(method):
        assert cw.warm_up_launch() is method
        inner(torch.empty(4, 8), w, torch.empty(4, 2))
    assert held[2].m == 4
    # Its constructor is a call as any other: the outermost.
    with cw._inside(method, cw._CONSTRUCTOR):
        inner(torch.empty(4, 8), w, torch.empty(4, 2))
    assert held[3] is method
    assert cw._local.call is None


def test_the_wrapper_keeps_nothing_and_raises_nothing_into_a_call(entry, monkeypatch):
    """The wrapper is in front of every launch: it must not keep a model's
    weights alive, leave a frame behind a call that raised, show one thread
    another's call, nor raise where the warm-up does."""
    import gc
    import weakref

    def body(x, w, ids, fail=False):
        if fail:
            raise ValueError("the call's own")
        return cw.warm_up_launch()

    wrapped = cw.replayed_entry(_TEST_ENTRY)(body)
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    layer = SimpleNamespace(w=torch.empty(8, 8))
    layer.w.weight_loader = layer.__eq__
    alive = weakref.ref(layer.w)
    assert wrapped(x, layer.w, ids) is not None
    del layer
    gc.collect()
    assert alive() is None
    with pytest.raises(ValueError):
        wrapped(x, torch.empty(8, 8), ids, fail=True)
    assert cw._local.call is None
    # Another thread is inside no call of this one's.
    seen = []

    def inside(x, w, ids):
        thread = threading.Thread(target=lambda: seen.append(cw.warm_up_launch()))
        thread.start()
        thread.join()
        return cw.warm_up_launch()

    assert cw.replayed_entry(_TEST_ENTRY)(inside)(x, torch.empty(8, 8), ids)
    assert seen == [None]
    # A warm-up that raises is no error of the launch's: it builds.
    monkeypatch.setattr(cw, "warm_up_call", lambda *a, **k: 1 / 0)
    assert wrapped(x, torch.empty(8, 8), ids) is None
    monkeypatch.setattr(cw, "capture", lambda *a: 1 / 0)
    assert wrapped(x, torch.empty(8, 8), ids) is None


def test_a_warm_up_under_way_is_not_asked_again_by_its_own_launch(entry, monkeypatch):
    again = []

    def reentrant(signature, on=False):
        again.append(cw.warm_up_launch())
        return "warmed up"

    monkeypatch.setattr(cw, "warm_up_call", reentrant)
    wrapped = cw.replayed_entry(_TEST_ENTRY)(lambda x, w, ids: cw.warm_up_launch())
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    assert wrapped(x, torch.empty(8, 8), ids).m == 4
    assert again == [None] and cw._local.busy is False
    # ``settle=False`` (a caller under a lock a replay waits for) reads only.
    quiet = cw.replayed_entry(_TEST_ENTRY)(
        lambda x, w, ids: (cw.warm_up_launch(settle=False), cw.warm_up_launch())
    )
    first, second = quiet(x, torch.empty(8, 8), ids)
    assert first is None and second.m == 4 and len(again) == 2


class _Model:
    def __init__(self, *, width, rank=0):
        pass


def test_an_instance_is_warmed_up_when_it_is_made(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setitem(
        cw.ENTRIES,
        "test_instance",
        cw.Entry(f"{__name__}:_Model", kind="instance", normalize=(("rank", 0),)),
    )

    class Model:
        @cw.replayed_entry("test_instance")
        def __init__(self, *, width, rank=0):
            self.inside = cw.warm_up_launch(settle=False)

        def forward(self):
            return cw.warm_up_launch(settle=False)

    Model = cw.strict_methods("forward")(Model)
    one = Model(width=4, rank=3)
    assert len(entry) == 1 and dict(entry[0].args)["rank"] == ("int", 0)
    assert one.inside is one._flydsl_call_signature
    assert one.forward() is one._flydsl_call_signature and cw._local.call is None
    # One that is not warmed up has no signature: its methods are not held.
    monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: aot_warm_up.SKIPPED)
    two = Model(width=8)
    assert two.inside is None and two.forward() is None
    assert not hasattr(two, "_flydsl_call_signature")
    # One made inside a warmed-up entry call is warmed up all the same: its
    # methods launch after that call.
    monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: "warmed up")
    made = []

    @cw.replayed_entry(_TEST_ENTRY)
    def call(x, w, ids):
        outer = cw.warm_up_launch()
        made.append(Model(width=16))
        return outer

    outer = call(torch.empty(4, 8), torch.empty(8, 8), torch.empty(4, 2))
    assert outer.entry == _TEST_ENTRY and made[0].inside is outer
    assert made[0].forward().entry == "test_instance"


def test_a_flydsl_that_cannot_be_watched_raises_nothing_into_a_call(entry, monkeypatch):
    from flydsl.compiler import jit_function

    monkeypatch.setattr(cw._install_compile_hook, "done", False, raising=False)
    monkeypatch.delattr(jit_function.JitFunction, "_trace")
    compile_ = jit_function.MlirCompiler.__dict__["compile"]
    monkeypatch.setattr(cw, "_ACTIVE", None)
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    x = torch.empty(4, 64)
    try:
        assert wrapped(x, torch.empty(8, 8), torch.empty(4, 4)) is x
        assert jit_function.MlirCompiler.__dict__["compile"] is compile_  # neither
    finally:
        cw._install_compile_hook.done = True


def test_a_jit_trace_inside_an_entry_call_asks_for_its_warm_up(entry, monkeypatch):
    """A kernel that goes through no AOT cache is traced at its first
    launch: the trace asks for the warm-up (whose replay compiled it), and
    strict mode refuses it after that."""
    from flydsl.compiler import jit_function

    traced = []
    monkeypatch.setattr(
        jit_function.JitFunction, "_trace", lambda self, *a, **k: traced.append(self)
    )
    monkeypatch.setattr(cw._install_compile_hook, "done", False, raising=False)
    compile_ = jit_function.MlirCompiler.__dict__["compile"]
    try:
        cw._install_compile_hook()
        kernel = SimpleNamespace(func=_plain)
        trace = jit_function.JitFunction._trace
        trace(kernel)  # outside any entry call
        assert traced == [kernel] and not entry
        wrapped = cw.replayed_entry(_TEST_ENTRY)(lambda x, w, ids: trace(kernel))
        x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
        wrapped(x, torch.empty(8, 8), ids)
        assert len(traced) == 2 and len(entry) == 1
        monkeypatch.setenv(cw.STRICT_ENV, "1")
        monkeypatch.setattr(cw, "_violations", [])
        with pytest.raises(cw.StrictCompileError, match="JIT trace of _plain"):
            wrapped(x, torch.empty(8, 8), ids)
        assert len(traced) == 2

        # A trace that builds nothing (the AOT cache's verify mode traces an
        # entry it found) is no launch's: not refused, no warm-up asked.
        def verifying(x, w, ids):
            with cw.not_a_launch():
                return trace(kernel)

        before = len(entry)
        cw.replayed_entry(_TEST_ENTRY)(verifying)(x, torch.empty(8, 8), ids)
        assert len(traced) == 3 and len(entry) == before
    finally:
        jit_function.MlirCompiler.compile = compile_
        cw._install_compile_hook.done = True


def test_a_call_a_settled_replay_made_is_not_replayed_again(replay_env):
    """Two signatures of one caller differ where a single call leaves open
    what follows M: the replay of the first made the second call too."""
    from aiter.ops.flydsl import aot_warm_up

    # A scale of as many rows as there are experts, at M = that many.
    fixed = _sig(**_call(4, scale=torch.empty(8, 1)))
    assert cw.warm_up_call(fixed) == aot_warm_up.WARMED_UP
    at_eight = _sig(**_call(8, scale=torch.empty(8, 1)))
    assert at_eight.key() != fixed.key() and cw.covers(fixed, at_eight)
    assert cw.warm_up_call(at_eight) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 1
    # A scale of M rows is another caller's.
    per_token = _sig(**_call(4, scale=torch.empty(4, 1)))
    assert not cw.covers(fixed, per_token)
    assert cw.warm_up_call(per_token) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 2
    # One token: whatever layout the tensors of M rows have.
    assert cw.covers(fixed, _sig(**_call(1, scale=torch.empty(8, 1))))


def test_token_rows_padded_to_whole_blocks_follow_the_token_count(entry):
    """A caller pads a scale to whole blocks of rows (32, 256), or an
    activation by a row for an odd M: the padding is in the signature, the
    row count is not."""

    def pad(m, q):
        return -(-m // q) * q

    def call(m, q):
        return _call(m, ids=torch.empty(pad(m, q), 4, dtype=torch.int32))

    for q in (2, 32, 256):
        signature = _sig(**call(q + 5, q))
        ids = dict(signature.args)["ids"]
        assert (ids.token_dim, ids.token_pad) == (0, q), q
        for m in (1, 7, q, q + 1, 5 * q + 3):
            assert cw.remake_call(signature, m)["ids"].shape == (pad(m, q), 4)
            assert cw.covers(signature, _sig(**call(m, q))), (q, m)
        assert not cw.covers(signature, _sig(**_call(3 * q + 1)))
    # At a multiple of the block the rows say nothing of the padding: the
    # next call that shows it is another signature, whose replay covers both.
    exact = _sig(**call(32, 32))
    assert dict(exact.args)["ids"].token_pad == 1
    padded = _sig(**call(8, 32))
    assert not cw.covers(exact, padded) and cw.covers(padded, _sig(**call(32, 32)))


def test_a_flat_token_argument_has_its_tokens_in_every_leading_dimension(
    entry, monkeypatch
):
    """``[..., K]`` activations a GEMM flattens: M is the product of the
    leading dimensions, however a caller splits it."""
    monkeypatch.setitem(
        cw.ENTRIES,
        _TEST_ENTRY,
        dataclasses.replace(cw.ENTRIES[_TEST_ENTRY], flat=("x",)),
    )

    def call(*lead):
        return _call(
            1,
            x=torch.empty(*lead, 64, dtype=torch.bfloat16),
            ids=torch.empty(math.prod(lead), 4, dtype=torch.int32),
        )

    base = _sig(**call(2, 5))
    assert base.m == 10
    assert base.key() == _sig(**call(1, 7)).key() == _sig(**call(3, 3)).key()
    assert base.key() != _sig(**call(2, 5, 1)).key()  # another rank
    assert base.key() != _sig(**call(10)).key()
    remade = cw.remake_call(base, 33)
    assert remade["x"].shape == (33, 1, 64) and remade["ids"].shape == (33, 4)
    assert cw.covers(base, _sig(**call(4, 4)))
    short = call(4, 4)
    short["ids"] = short["ids"][:15]
    assert not cw.covers(base, _sig(**short))


def _hook(**kwargs):
    return "stood in"


def test_a_caller_s_hook_is_stood_in_for(entry, monkeypatch):
    """A closure of the caller's no replay can remake (``_stage2_override``):
    the signature says that it is set, and the replay passes the entry's
    stand-in."""
    monkeypatch.setitem(
        cw.ENTRIES,
        _TEST_ENTRY,
        dataclasses.replace(
            cw.ENTRIES[_TEST_ENTRY], stand_ins=(("hook", f"{__name__}:_hook"),)
        ),
    )
    one = _sig(**_call(4, hook=lambda **kw: 1))
    two = _sig(**_call(9, hook=lambda **kw: 2))
    assert one.key() == two.key() != _sig(**_call(4, hook=None)).key()
    assert all(cw._replayable(spec) for _, spec in one.args)
    assert cw.remake_call(pickle.loads(pickle.dumps(one)), 3)["hook"] is _hook
    assert cw.remake_call(_sig(**_call(4, hook=None)), 3)["hook"] is None


def test_strict_mode_raises_at_a_build_inside_a_warmed_up_call(entry, monkeypatch):
    signature = _sig(**_call(4, limit=7.0))
    monkeypatch.setattr(cw, "_violations", [])
    cw.check_launch("kernel_a", "AOT cache miss of")  # outside any entry call
    with cw._inside(signature):
        cw.check_launch("kernel_a", "AOT cache miss of")  # strict mode is off
        monkeypatch.setenv(cw.STRICT_ENV, "yes")
        with pytest.raises(cw.StrictCompileError) as error:
            cw.check_launch("kernel_a", "AOT cache miss of")
    message = str(error.value)
    assert "kernel_a" in message and "limit=('float', 7.0)" in message
    assert "x=Tensor[M,64]" in message and "arch=gfx950" in message
    assert cw.violations() == [("kernel_a", signature)]
    # A call that is not warmed up is held to nothing.
    monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: "skipped")
    wrapped = cw.replayed_entry(_TEST_ENTRY)(
        lambda x, w, ids: cw.check_launch("kernel_b", "AOT cache miss of")
    )
    wrapped(torch.empty(4, 64), torch.empty(8, 8), torch.empty(4, 4))
    assert len(cw.violations()) == 1


def test_an_aot_cache_miss_warms_the_call_up_and_looks_again(
    entry, monkeypatch, tmp_path
):
    """A launch that finds no entry on disk asks for the warm-up of the
    entry call it is part of, then looks again; what is still missing is
    built at the launch, or refused by strict mode before it builds."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl import aot_cache

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    cache = aot_cache.FlyDSLAotCache("test_call_warm_up_strict", sources=())
    events = []
    on_disk = []

    class Built(Exception):
        pass

    def launch_build(*a):
        events.append("build")
        raise Built

    def find(out_dir, digest, args):
        events.append("find")
        return None if not on_disk else pytest.fail("loaded")

    def warm_up_call(signature, on=False):
        events.append(f"warm-up M={signature.m}")
        return "warmed up"

    monkeypatch.setattr(cache, "_launch_build", launch_build)
    monkeypatch.setattr(cache, "_find", find)
    monkeypatch.setattr(cw, "warm_up_call", warm_up_call)

    @flyc.jit
    def launch(n: fx.Constexpr[int]):
        pass

    def resolve():
        cache._resolve(("k", 1), lambda: launch, (1,))

    # Outside an entry call: built at the launch, as ever.
    with pytest.raises(Built):
        resolve()
    assert events == ["find", "build"]
    # Inside one: its warm-up first, another look, then the build; a second
    # miss of the same call asks for no second warm-up.
    del events[:]

    @cw.replayed_entry(_TEST_ENTRY)
    def call(x, w, ids):
        for _ in range(2):
            with pytest.raises(Built):
                resolve()

    call(torch.empty(6, 64), torch.empty(8, 8), torch.empty(6, 4))
    assert events == ["find", "warm-up M=6", "find", "build", "find", "find", "build"]
    # Strict mode: refused before it builds.
    del events[:]
    monkeypatch.setenv(cw.STRICT_ENV, "1")

    @cw.replayed_entry(_TEST_ENTRY)
    def strict_call(x, w, ids):
        with pytest.raises(cw.StrictCompileError):
            resolve()

    strict_call(torch.empty(6, 64), torch.empty(8, 8), torch.empty(6, 4))
    assert events == ["find", "warm-up M=6", "find"]


def test_switches_take_the_usual_spellings(monkeypatch):
    from aiter.aot.flydsl import common
    from aiter.ops.flydsl import aot_warm_up

    for value, on in (
        ("1", True),
        ("true", True),
        ("Yes", True),
        ("ON", True),
        ("0", False),
        ("false", False),
        ("no", False),
        (" Off ", False),
    ):
        monkeypatch.setenv("X_SWITCH", value)
        assert cw.env_flag("X_SWITCH", not on) is on
        assert common.prebuild_asked("X_SWITCH") is on
        assert aot_warm_up.switched_off("X_SWITCH") is (not on)
    monkeypatch.setenv("X_SWITCH", "maybe")
    assert cw.env_flag("X_SWITCH", True) and not common.prebuild_asked("X_SWITCH")
    for name in ("AITER_FLYDSL_AOT_RUNTIME_BUILD", "COMPILE_ONLY", "AITER_AOT_REPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(aot_warm_up.ENV, "false")
    assert not aot_warm_up.enabled()
    monkeypatch.setenv(aot_warm_up.ENV, "on")
    assert aot_warm_up.enabled()


@pytest.fixture
def replay_env(tmp_path, monkeypatch, entry):
    """The warm-up of a signature on gfx950 / 256 CUs, its replay process
    recorded instead of started."""
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    state = SimpleNamespace(commands=[], returncode=0)

    def run(command, env, **kwargs):
        state.commands.append((command, env))
        return SimpleNamespace(returncode=state.returncode)

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    for name in (
        "AITER_FLYDSL_AOT_RUNTIME_BUILD",
        "COMPILE_ONLY",
        "AITER_AOT_REPLAY",
        "AITER_FLYDSL_AOT_CACHE",
        aot_warm_up.ENV,
        aot_warm_up.SHAPES_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)
    monkeypatch.setattr(
        cw, "_serve", lambda command, env, log, timeout: run(command, env).returncode
    )
    table = tmp_path / "tuned.csv"
    table.write_text("a,b\n1,2\n")
    monkeypatch.setitem(
        cw.ENTRIES,
        _TEST_ENTRY,
        dataclasses.replace(cw.ENTRIES[_TEST_ENTRY], tables=f"{__name__}:_tables"),
    )
    _TABLES[:] = [str(table)]
    monkeypatch.setattr(cw, "warm_up_call", _REAL_WARM_UP_CALL)

    def new_process():
        monkeypatch.setattr(cw, "_settled", {})
        monkeypatch.setattr(cw, "_replayed", [])

    new_process()
    state.table = table
    state.new_process = new_process
    return state


_TABLES: list = []
_REAL_WARM_UP_CALL = cw.warm_up_call


def _tables():
    return list(_TABLES)


def test_a_signature_is_replayed_once_and_stamped(replay_env):
    from aiter.ops.flydsl import aot_warm_up

    signature = _sig(**_call(4, limit=7.0))
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert cw.warm_up_call(_sig(**_call(64, limit=7.0))) == aot_warm_up.WARMED_UP
    [(command, env)] = replay_env.commands
    assert cw.REPLAY_MODULE in command and env["AITER_AOT_REPLAY"] == "1"
    spec = pathlib.Path(command[command.index("--spec") + 1])
    assert pickle.loads(spec.read_bytes()).key() == signature.key()
    assert command[command.index("--arch") + 1] == "gfx950"
    # Another process finds the stamp; another signature, or another table,
    # is replayed.
    replay_env.new_process()
    assert cw.warm_up_call(signature) == aot_warm_up.ALREADY_WARMED_UP
    assert cw.warm_up_call(_sig(**_call(4, limit=8.0))) == aot_warm_up.WARMED_UP
    replay_env.new_process()
    replay_env.table.write_text("a,b\n1,3\n")
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 3


def test_a_warm_up_holds_under_the_variables_and_the_bound_it_ran_under(
    replay_env, monkeypatch
):
    """A variable the host code reads (whatever its name) is in the stamp;
    this process's settled warm-up is that of the variables, the cache
    directory and the token bound it ran under; a call of more tokens than
    the bound is replayed at its own token count."""
    from aiter.ops.flydsl import aot_warm_up

    assert "GPTOSS_SWIGLU_MXFP4_BF16_BOUND" in dict(aot_warm_up._stamp_env())
    assert not {"HIP_VISIBLE_DEVICES", "COMPILE_ONLY", "PATH"} & set(
        dict(aot_warm_up._stamp_env())
    )
    signature = _sig(**_call(4, limit=7.0))
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert cw.warm_up_call(_sig(**_call(9, limit=7.0))) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 1
    monkeypatch.setenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", "16")
    assert cw._known(signature) is None
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 2
    monkeypatch.delenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND")
    assert cw._known(signature) is not None  # as it was replayed first
    # Past the bound: its own signature, replayed at that token count.
    monkeypatch.setenv(cw.MAX_M_ENV, "64")
    small, big = _sig(**_call(8, limit=7.0)), _sig(**_call(100, limit=7.0))
    assert cw.warm_up_call(small) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 3
    assert not cw.covers(small, big) and big.key() != small.key()
    assert cw.warm_up_call(big) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 4
    assert cw.warm_up_call(_sig(**_call(100, limit=7.0))) == aot_warm_up.WARMED_UP
    assert cw.warm_up_call(_sig(**_call(101, limit=7.0))) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 5


def test_a_failed_replay_is_not_stamped_and_not_run_again_at_once(replay_env):
    from aiter.ops.flydsl import aot_warm_up

    replay_env.returncode = 1
    signature = _sig(**_call(4))
    assert cw.warm_up_call(signature) == aot_warm_up.FAILED
    replay_env.new_process()
    replay_env.returncode = 0
    assert cw.warm_up_call(signature) == aot_warm_up.FAILED
    assert len(replay_env.commands) == 1


def test_no_device_is_a_quiet_skip(replay_env, monkeypatch):
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    def no_device():
        raise RuntimeError("Unable to detect a ROCm GPU architecture")

    logged = []
    handler = logging.Handler(logging.INFO)
    handler.emit = logged.append
    monkeypatch.setattr(aot_cache, "_target_arch", no_device)
    aot_warm_up.logger.addHandler(handler)
    try:
        assert cw.warm_up_call(_sig(**_call(4))) == aot_warm_up.SKIPPED
    finally:
        aot_warm_up.logger.removeHandler(handler)
    assert not replay_env.commands and not logged


@pytest.mark.parametrize(
    "name", ["AITER_FLYDSL_AOT_WARM_UP", "AITER_FLYDSL_AOT_WARM_UP_SHAPES"]
)
def test_the_warm_up_switches_turn_a_call_s_warm_up_off(replay_env, monkeypatch, name):
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(name, "off")
    assert cw.warm_up_call(_sig(**_call(4))) == aot_warm_up.OFF
    assert not replay_env.commands


def test_the_token_counts_a_replay_starts_with():
    from aiter.aot.flydsl import call_replay

    points = call_replay.token_points(3000, bound=1 << 20)
    assert set(range(17)) <= set(points) and 3000 in points
    for power in (32, 1024, 131072, 1 << 20):
        assert {power - 1, power, power + 1} & set(points) == (
            {power - 1, power, power + 1} if power < (1 << 20) else {power - 1, power}
        )
    assert {32767, 32768, 131071, 131072, 262144, 524288} <= set(points)
    assert max(points) == 1 << 20
    assert max(call_replay.token_points(5_000_000, bound=1024)) == 5_000_000


def test_the_replay_bisects_where_the_kernels_change(monkeypatch):
    from aiter.aot.flydsl import call_replay

    def result(m):
        if m >= 900:
            return {"m": m, "error": "refused"}
        kernel = "a" if m < 100 else "b" if m < 300 else "c"
        return {"m": m, "entries": [["c", kernel]], "kernels": []}

    named = {m: result(m) for m in (1, 64, 128, 512, 1024, 1 << 20)}

    # Also between the last M the runtime serves and the first it refuses:
    # the kernels may change there (at 700 here).
    def result(m, result=result):
        if 700 <= m < 900:
            return {"m": m, "entries": [["c", "d"]], "kernels": []}
        return result(m)

    assert call_replay._pairs(named) == [(64, 128), (128, 512), (512, 1024)]
    for low, high in call_replay._pairs(named):
        assert call_replay._bisect_pair(low, high, result, named)
    assert {99, 100, 299, 300, 699, 700, 899, 900} <= set(named)
    # Some tens of token counts; nothing between two M that request the
    # same, nor between two refused ones.
    assert len(named) < 60 and not [m for m in named if 1024 < m < 1 << 20]

    # Where the request follows the exact M, it stops.
    def exact(m):
        return {"m": m, "entries": [["c", str(m)]], "kernels": []}

    named = {m: exact(m) for m in (1, 1 << 20)}
    monkeypatch.setattr(call_replay, "_PAIR_POINTS", 64)
    assert not call_replay._bisect_pair(1, 1 << 20, exact, named) and len(named) <= 70


def test_the_token_counts_of_the_tuned_rows_and_the_tile_edges(tmp_path):
    """The runtime's lookups change rows at the token counts its tables are
    tuned at; for an entry whose launches follow M's tile counts (a GEMM),
    every tile edge is named."""
    from aiter.aot.flydsl import call_replay

    table = tmp_path / "tuned.csv"
    table.write_text("gfx,M,N,K\ngfx950,100,8,8\ngfx950,3000,8,8\n# a comment\n")
    moe = tmp_path / "moe.csv"
    moe.write_text("token,expert\n777,8\n")
    points = call_replay.token_points(None, bound=4096, tables=(str(table), str(moe)))
    assert {99, 100, 101, 2999, 3000, 3001, 776, 777, 778} <= set(points)
    assert 1600 not in points
    # Only the rows of an N and K the call's tensors have (K: also packed
    # two values a byte); a table without those columns has none to tell.
    table.write_text(
        "gfx,M,N,K\ngfx950,100,8,64\ngfx950,3000,8,512\ngfx950,5000,9,64\n"
    )
    for sizes, tuned in (
        ({8, 64}, {100, 777}),
        ({8, 32}, {100, 777}),
        ({8, 512, 5}, {3000, 777}),
    ):
        points = set(
            call_replay.token_points(None, 8192, (str(table), str(moe)), sizes=sizes)
        )
        assert {100, 3000, 5000, 777} & points == tuned, sizes
    tiled = call_replay.token_points(None, bound=1 << 20, tiles=True)
    assert {1599, 1600, 1601, 16367, 16368, 16369, 16640, 16641, 130816, 131072} <= set(
        tiled
    )
    assert 16400 not in tiled and 131328 not in tiled and max(tiled) <= 1 << 20


def test_what_an_error_at_a_token_count_says_of_it(tmp_path):
    """The runtime's own refusal, another backend's launch (which a dry run
    cannot follow), or the dry run failing: only the last fails a replay."""
    from aiter.aot.flydsl import call_replay
    from aiter.aot.flydsl.dry_run import GpuRuntimeReached

    def raised(error, filename="host.py"):
        code = compile("def launch(error):\n    raise error\n", filename, "exec")
        scope = {}
        exec(code, scope)
        try:
            scope["launch"](error)
        except Exception as caught:  # noqa: BLE001
            return caught

    verdict = call_replay._verdict
    for error in (
        ValueError("no"),
        NotImplementedError(),
        RuntimeError("M exceeds"),
        AssertionError(),
    ):
        assert verdict(raised(error)) == call_replay._REFUSED
    for error in (
        TypeError("stand-in"),
        AttributeError("x"),
        NameError("y"),
        GpuRuntimeReached("z"),
    ):
        assert verdict(raised(error)) == call_replay._FAILED
    triton = str(tmp_path / "triton" / "runtime.py")
    assert (
        verdict(raised(TypeError("old layout"), triton)) == call_replay._OTHER_BACKEND
    )
    assert (
        verdict(raised(RuntimeError("no driver"), triton)) == call_replay._OTHER_BACKEND
    )
    assert verdict(raised(GpuRuntimeReached("z"), triton)) == call_replay._FAILED


def test_a_device_probe_is_answered_both_ways(monkeypatch):
    """A host query that asks which kernels the live device has cannot be
    answered in a replay (the device is hidden): the call is replayed under
    either answer, and refused only where it is under both."""
    from aiter.aot.flydsl import call_replay

    seen = []

    def run(signature, m):
        answer = None
        if m != "no probe":
            call_replay._Probes.asked = True
            answer = call_replay._Probes.answer
        seen.append(answer)
        if m == "refused under 1" and answer == 1 or m == "refused":
            raise ValueError("no kernel")

    monkeypatch.setattr(call_replay, "_run", run)
    call_replay._run_each_answer(None, "no probe")
    assert seen == [None]
    del seen[:]
    call_replay._run_each_answer(None, "probe")
    assert seen == [1, 0]
    call_replay._run_each_answer(None, "refused under 1")
    with pytest.raises(ValueError):
        call_replay._run_each_answer(None, "refused")


_SERVER = """
import json, os, sys, time
answers = os.fdopen(int(sys.argv[sys.argv.index("--serve") + 1]), "w")
print("started", os.getpid())
for line in sys.stdin:
    request = json.loads(line)
    with open(request["log"], "a") as log:
        log.write("replayed %s by %d\\n" % (request["spec"], os.getpid()))
    if request["spec"].endswith("slow"):
        time.sleep(30)
    if request["spec"].endswith("exit"):
        sys.exit(0)
    if request["spec"].endswith("stale"):
        answers.write("another.request 0\\n")
    answers.write("%s %d\\n" % (request["id"], 3 if request["spec"].endswith("fail") else 0))
    answers.flush()
"""


def test_the_replay_server_serves_one_signature_after_another(tmp_path, monkeypatch):
    """A process's replays share one replay process (it imports aiter once),
    started anew where it ended, timed out, or its environment changed."""
    script = tmp_path / "server.py"
    script.write_text(_SERVER)
    monkeypatch.setattr(cw, "_server", None)
    env = dict(os.environ)

    def command(spec):
        return [sys.executable, str(script), "--spec", spec, "--arch", "gfx950"]

    def log(name):
        return tmp_path / f"{name}.log"

    def pid(name):
        return log(name).read_text().split()[-1]

    try:
        assert cw._serve(command("a"), env, log("a"), 30) == 0
        assert cw._serve(command("b"), env, log("b"), 30) == 0
        assert pid("a") == pid("b") and "replayed b" in log("b").read_text()
        assert cw._serve(command("fail"), env, log("c"), 30) == 3
        assert pid("c") == pid("a")
        # Another environment is another replay process.
        assert cw._serve(command("d"), {**env, "A_SWITCH": "1"}, log("d"), 30) == 0
        assert pid("d") != pid("a")
        # One that ended before it answered is started once more.
        assert cw._serve(command("exit"), {**env, "A_SWITCH": "1"}, log("e"), 30) == (
            "the replay process ended"
        )
        assert cw._serve(command("f"), {**env, "A_SWITCH": "1"}, log("f"), 30) == 0
        assert pid("f") != pid("d")
        # One that takes too long is stopped.
        assert "timed out" in cw._serve(
            command("slow"), {**env, "A_SWITCH": "1"}, log("g"), 0.5
        )
        assert cw._server is None
        # So is one this process is interrupted waiting for: its answer must
        # not be read for the next signature.
        assert cw._serve(command("h"), env, log("h"), 30) == 0

        def interrupted(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(cw.select, "poll", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cw._serve(command("fail"), env, log("i"), 30)
        monkeypatch.undo()
        assert cw._server is None and cw._serve(command("j"), env, log("j"), 30) == 0
        # Also one interrupted right after the request went out, before
        # this process began to wait.
        dumps = cw.json.dumps
        monkeypatch.setattr(cw.json, "dumps", lambda *a: interrupted())
        with pytest.raises(KeyboardInterrupt):
            cw._serve(command("fail"), env, log("k"), 30)
        monkeypatch.setattr(cw.json, "dumps", dumps)
        assert cw._server is None and cw._serve(command("l"), env, log("l"), 30) == 0
        # An answer to another request is no answer to this one.
        assert cw._serve(command("stale"), env, log("m"), 30) == (
            "the replay process ended"
        )
        # A process with many files open (select refuses a descriptor past
        # 1023) waits all the same.
        held = [open(os.devnull) for _ in range(1100)]
        try:
            cw._stop_server()
            assert cw._serve(command("n"), env, log("n"), 30) == 0
        finally:
            for f in held:
                f.close()
    finally:
        cw._stop_server()


def test_the_replay_builds_each_absent_entry_at_the_first_m_that_lacks_it():
    from aiter.aot.flydsl import call_replay

    named = {
        64: {"absent": [["c", "b"]]},
        1: {"absent": [["c", "a"]]},
        5: {"absent": [["c", "a"], ["c", "b"]]},
        900: {"error": "refused", "absent": [["c", "d"]]},  # requested before it
    }
    assert call_replay._absent(named) == {("c", "a"): 1, ("c", "b"): 5, ("c", "d"): 900}


def test_an_export_that_fails_fails_a_warm_up_s_job(monkeypatch, tmp_path):
    from aiter.aot.flydsl import common
    from aiter.ops.flydsl import aot_cache

    def worker(**job):
        aot_cache._export_failures.append("a_cache key: the export failed")
        return {"kernel_name": "k", "compile_time": 1.0}

    out = tmp_path / "result.json"
    monkeypatch.setenv(aot_cache.ENTRIES_ONLY_ENV, "1")
    common._run_one_to_file(worker, {"kernel_name": "k"}, str(out))
    import json

    assert json.loads(out.read_text())["compile_time"] is None
    monkeypatch.delenv(aot_cache.ENTRIES_ONLY_ENV)
    common._run_one_to_file(worker, {"kernel_name": "k"}, str(out))
    assert json.loads(out.read_text())["compile_time"] == 1.0
    aot_cache.take_export_failures()


def test_every_entry_is_wrapped_where_it_is_defined():
    """Each entry the warm-up replays is the function its callers call, and
    the lookups no longer warm anything up themselves."""
    pytest.importorskip("aiter.fused_moe")
    for name, entry in cw.ENTRIES.items():
        try:
            target = cw.target_of(name)
        except ImportError:  # MegaMoE without mori
            assert entry.kind == "instance", entry.target
            continue
        if entry.kind == "instance":
            target = target.__init__
        assert getattr(target, "__wrapped_entry__", None) == name, entry.target
        # The wrapper is the function the entry names, or sits beneath the
        # decorators of the public name.
        public = cw.resolve(entry.target)
        assert entry.kind == "instance" or inspect.unwrap(public) is inspect.unwrap(
            target
        )
    for path in (
        "aiter/fused_moe.py",
        "aiter/moev2/dispatch/resolver.py",
        "aiter/ops/flydsl/grouped_moe_gfx1250.py",
        "aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py",
    ):
        source = (_REPO_ROOT / path).read_text()
        assert "warm_up_tuned_shape" not in source and "warm_up_instance" not in source
    assert not (_REPO_ROOT / "aiter/ops/flydsl/moe_warm_up.py").exists()


# --- Regressions, compile-only on gfx950 ----------------------------------

_CASES = pathlib.Path(__file__).with_name("flydsl_call_warm_up_cases.py")


def _replay_process(tmp_path, arch="gfx950"):
    from aiter.aot.flydsl.common import replay_env as env_of

    env = env_of(arch, 32)
    env.update(
        SIM_ARCH=arch,
        PYTHONPATH=os.pathsep.join(p for p in sys.path if isinstance(p, str)),
        AITER_FLYDSL_AOT_CACHE_DIR=str(tmp_path / "aot"),
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "fly"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("AITER_FLYDSL_AOT_WARM_UP", None)
    return env


def _run(command, env, cwd):
    proc = subprocess.run(
        command, env=env, cwd=cwd, capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "case,m0,arch",
    [
        # (1) MiniMax-M3.1 EP4: a BF16 combine wire, never warmed up before.
        ("mega_m31_bf16", 0, "gfx950"),
        # (2) #9360 _unsorted rows: with an expert mask, and M * topk > E.
        ("unsorted_ep", 4, "gfx950"),
        ("unsorted", 1, "gfx950"),
        # (3) a swiglu_limit with no row of the limit table.
        ("swiglu_limit", 16, "gfx950"),
        # (4) test_moe_2stage -q 7 -a Swiglu: fp8 activations, bias, pads.
        ("q7_swiglu", 64, "gfx950"),
        # (5) GEMM callers, each through its public entry: a tuned shape, an
        # untuned one, [1, M, K] activations, scales padded to 256 rows.
        ("gemm_a16w16_384_7168", 8, "gfx950"),
        ("gemm_a16w16_3d_1000_3000", 5, "gfx950"),
        ("gemm_bpreshuffle_7168_1536", 3, "gfx950"),
        ("gemm_mxscale_640_5120", 100, "gfx950"),
        ("gemm_mxfp8_6288_7168", 8, "gfx950"),
        ("gemm_a4w4_256_7168", 40, "gfx950"),
        # (6) and on gfx1250, where a cluster launch that fits one workgroup
        # runs the plain kernel.
        ("gemm_a16w16_384_5120", 8, "gfx1250"),
        ("gemm_bpreshuffle_2112_7168", 3, "gfx1250"),
        ("gemm_mxscale_1792_5120", 100, "gfx1250"),
        ("gemm_mxfp8_8192_1536", 8, "gfx1250"),
        ("gemm_a4w4_3584_7168", 40, "gfx1250"),
    ],
)
def test_a_warmed_up_call_builds_nothing_at_any_token_count(tmp_path, case, m0, arch):
    pytest.importorskip("aiter.fused_moe")
    if case.startswith("mega_"):
        pytest.importorskip("aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2")
    env = _replay_process(tmp_path, arch)
    sig = tmp_path / "sig.pkl"
    code, out = _run(
        [sys.executable, str(_CASES), "capture", case, str(m0), str(sig)],
        env,
        _REPO_ROOT,
    )
    assert code == 0, out[-4000:]
    code, out = _run(
        [
            sys.executable,
            "-m",
            cw.REPLAY_MODULE,
            "--arch",
            arch,
            "--cu-num",
            "256",
            "--entries-only",
            "--spec",
            str(sig),
        ],
        env,
        _REPO_ROOT,
    )
    assert code == 0, out[-6000:]
    report = tmp_path / "check.json"
    code, out = _run(
        [sys.executable, str(_CASES), "check", case, str(report)], env, _REPO_ROOT
    )
    assert code == 0, out[-4000:]
    import json

    totals = json.loads(report.read_text())["totals"]
    assert totals["miss"] == 0 and totals["error"] == 0, out[-4000:]
    assert totals["hit"] >= (1 if case.startswith("mega_") else 40), totals
