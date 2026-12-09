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


def test_only_a_warmed_up_call_is_held_to_strict_mode(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    binder = cw._Binder(_plain, skip_self=False)
    args = (torch.empty(3, 64), torch.empty(8, 8), torch.empty(3, 2))
    for outcome, held in (
        (aot_warm_up.WARMED_UP, True),
        (aot_warm_up.ALREADY_WARMED_UP, True),
        (aot_warm_up.SKIPPED, False),
        (aot_warm_up.FAILED, False),
        (aot_warm_up.NO_JOB, False),
    ):
        monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: outcome)
        signature, _, _ = cw._enter(
            _TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], binder, {}, args, {}
        )
        assert (signature is not None) is held, outcome
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP", "0")
    monkeypatch.setattr(cw, "capture", lambda *a: pytest.fail("captured while off"))
    assert (
        cw._enter(_TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], binder, {}, args, {}) == cw._OFF
    )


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


def test_the_outermost_entry_call_is_warmed_up_once_per_call(entry, monkeypatch):
    calls = []

    @cw.replayed_entry(_TEST_ENTRY)
    def outer(x, w, ids, **kw):
        calls.append("outer")
        return inner(x, w, ids, **kw)

    @cw.replayed_entry(_TEST_ENTRY)
    def inner(x, w, ids, **kw):
        calls.append("inner")
        return x

    w = torch.empty(8, 8)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    outer(torch.empty(5, 8), w, torch.empty(5, 2), mode="b")
    assert calls == ["outer", "inner"] * 2
    assert len(entry) == 2 and entry[0].m == 3 and entry[1].m == 5
    # A process that does not warm up pays one attribute test.
    monkeypatch.setattr(cw, "_ACTIVE", False)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert len(entry) == 2
    # Nor does a call torch.compile traces.
    monkeypatch.setattr(cw, "_ACTIVE", True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert len(entry) == 2


def test_a_settled_call_is_told_without_making_its_signature_again(entry, monkeypatch):
    """Every launch passes the wrapper: a call like a settled one costs a
    comparison of its arguments, not a signature."""
    made = []
    capture = cw.capture
    monkeypatch.setattr(cw, "capture", lambda *a: made.append(1) or capture(*a))
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    w = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)
    w.is_shuffled = True
    x = torch.empty(64, 64, dtype=torch.bfloat16)
    ids = torch.empty(64, 4, dtype=torch.int32)

    def call(m, **kw):
        return wrapped(x[:m], w, ids[:m], **{"limit": 7.0, "mode": "a", **kw})

    call(5)
    assert (len(made), len(entry)) == (1, 1)
    for m in (1, 5, 9, 64):
        call(m)
    # The same weight as another object (a view made at each call).
    view = w.view(8, 128, 64)
    view.is_shuffled = True
    wrapped(x[:3], view, ids[:3], limit=7.0, mode="a")
    assert (len(made), len(entry)) == (1, 1)
    # Anything of the signature that differs is another call.
    other = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)  # no attribute
    for change in (
        lambda: call(5, limit=8.0),
        lambda: call(5, mode="b"),
        lambda: call(5, limit=7),  # an int is no float
        lambda: wrapped(x[:5], other, ids[:5], limit=7.0, mode="a"),
        lambda: wrapped(x[:5, :32], w, ids[:5], limit=7.0, mode="a"),
        lambda: wrapped(x[:5], w, ids[:4], limit=7.0, mode="a"),
        lambda: wrapped(x[:5].float(), w, ids[:5], limit=7.0, mode="a"),
    ):
        before = len(made)
        change()
        assert len(made) == before + 1
    # A weight changed in place is no longer the settled call's: told when
    # the whole plan is next compared.
    w.is_shuffled = False
    before = len(made)
    for _ in range(cw._VERIFY_EVERY + 1):
        call(5)
    assert len(made) == before + 1
    # A strided activation has no plan: its signature is made at each call.
    strided = torch.empty(64, 128, dtype=torch.bfloat16)[:, ::2]
    for _ in range(2):
        before = len(made)
        wrapped(strided[:5], w, ids[:5])
        assert len(made) == before + 1


def test_the_plans_of_many_layers_are_filed_by_their_weight(entry, monkeypatch):
    """A model's linear layers are one entry called with many weights: a
    call is compared with the plans of its own weight shape, and no number
    of layers leaves one without a plan."""
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    weights = [torch.empty(8 + i, 8) for i in range(100)]
    for w in weights:
        wrapped(x, w, ids)
    made, fitted = [], []
    capture, fits = cw.capture, cw._fits
    monkeypatch.setattr(cw, "capture", lambda *a: made.append(1) or capture(*a))
    monkeypatch.setattr(cw, "_fits", lambda *a: fitted.append(1) or fits(*a))
    for w in weights:
        wrapped(x, w, ids)
    # Each found by its own weight: none compared with another layer's.
    assert not made and not fitted
    # A weight passed as another object at every call (a view) is compared
    # with the plans, and filed under some of those objects.
    for _ in range(cw._MAX_ALIASES + 3):
        wrapped(x, weights[0].view(8, 8), ids)
    assert not made and fitted


def test_a_plan_keeps_no_weight_and_raises_nothing_into_a_call(entry, monkeypatch):
    """The wrapper is in front of every launch: it must not keep a model's
    weights alive, nor raise where an argument is one it cannot compare."""
    import gc
    import weakref

    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    layer = SimpleNamespace(w=torch.empty(8, 8))
    # As vLLM hangs a loader on a weight: a bound method of its layer.
    layer.w.weight_loader = layer.__eq__
    layer.w.is_shuffled = True
    alive = weakref.ref(layer.w)
    wrapped(x, layer.w, ids)
    wrapped(x, layer.w, ids)
    del layer
    gc.collect()
    assert alive() is None
    # A tensor-valued attribute has no plan (comparing it would raise).
    tagged, other = torch.empty(8, 8), torch.empty(8, 8)
    tagged.table = other.table = torch.empty(3)
    wrapped(x, tagged, ids)
    assert wrapped(x, other, ids) is x
    # A plan check that raises (an argument of another kind) is no error of
    # the call's.
    monkeypatch.setattr(cw, "_fits", lambda *a: 1 / 0)
    assert wrapped(x, torch.empty(8, 8), ids) is x


def test_an_entry_call_that_is_not_warmed_up_leaves_its_inner_entries_theirs(
    entry, monkeypatch
):
    from aiter.ops.flydsl import aot_warm_up

    seen = []

    def warm_up_call(signature, on=False):
        seen.append(signature.m)
        return aot_warm_up.SKIPPED if len(seen) == 1 else aot_warm_up.WARMED_UP

    monkeypatch.setattr(cw, "warm_up_call", warm_up_call)
    inner = cw.replayed_entry(_TEST_ENTRY)(_plain)
    outer = cw.replayed_entry(_TEST_ENTRY)(
        lambda x, w, ids, **kw: inner(x[:2], w, ids[:2])
    )
    outer(torch.empty(3, 8), torch.empty(8, 8), torch.empty(3, 2))
    assert seen == [3, 2]  # the outer call was skipped: the inner one asks


def test_the_warm_up_switched_off_is_not_asked_at_every_call(entry, monkeypatch):
    asked = []
    monkeypatch.setattr(cw, "_enabled", lambda e: asked.append(1) and False)
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    x, w, ids = torch.empty(3, 8), torch.empty(8, 8), torch.empty(3, 2)
    for _ in range(cw._ASK_AGAIN_AFTER + 2):
        wrapped(x, w, ids)
    assert len(asked) == 2 and not entry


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
    # A settled padded call is told by its arguments too.
    made = []
    capture = cw.capture
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    w = torch.empty(8, 8)
    x, ids = torch.empty(600, 64), torch.empty(768, 4, dtype=torch.int32)
    wrapped(x[:5], w, ids[:256])
    cw.capture = lambda *a: made.append(1) or capture(*a)
    try:
        wrapped(x[:200], w, ids[:256])
        wrapped(x[:300], w, ids[:512])
        assert not made
        wrapped(x[:300], w, ids[:256])
        assert made
    finally:
        cw.capture = capture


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
    made = []
    capture = cw.capture
    wrapped = cw.replayed_entry(_TEST_ENTRY)(_plain)
    w, ids = torch.empty(8, 8), torch.empty(64, 4, dtype=torch.int32)
    wrapped(torch.empty(2, 5, 64), w, ids[:10])
    monkeypatch.setattr(cw, "capture", lambda *a: made.append(1) or capture(*a))
    wrapped(torch.empty(1, 7, 64), w, ids[:7])
    wrapped(torch.empty(4, 4, 64), w, ids[:16])
    assert not made
    wrapped(torch.empty(4, 4, 64), w, ids[:15])
    assert made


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


def test_an_aot_cache_miss_inside_a_strict_call_raises_before_it_builds(
    entry, monkeypatch, tmp_path
):
    """The AOT cache asks strict mode before a launch builds a missing entry."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl import aot_cache

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    monkeypatch.setenv(cw.STRICT_ENV, "1")
    cache = aot_cache.FlyDSLAotCache("test_call_warm_up_strict", sources=())
    builds = []
    monkeypatch.setattr(cache, "_launch_build", lambda *a: builds.append(a))

    @flyc.jit
    def launch(n: fx.Constexpr[int]):
        pass

    signature = _sig(**_call(2))
    with cw._inside(signature), pytest.raises(cw.StrictCompileError):
        cache._resolve(("k", 1), lambda: launch, (1,))
    assert not builds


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
    assert call_replay._pairs(named) == [(64, 128), (128, 512)]
    for low, high in call_replay._pairs(named):
        assert call_replay._bisect_pair(low, high, result, named)
    assert {99, 100, 299, 300} <= set(named)
    # Some tens of token counts; nothing between two M that request the
    # same, nor past a refused one.
    assert len(named) < 40 and not [
        m for m in named if 512 < m < 1024 or 1024 < m < 1 << 20
    ]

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
    answers.write("%d\\n" % (3 if request["spec"].endswith("fail") else 0))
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

        monkeypatch.setattr(cw.select, "select", interrupted)
        with pytest.raises(KeyboardInterrupt):
            cw._serve(command("fail"), env, log("i"), 30)
        monkeypatch.undo()
        assert cw._server is None and cw._serve(command("j"), env, log("j"), 30) == 0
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
