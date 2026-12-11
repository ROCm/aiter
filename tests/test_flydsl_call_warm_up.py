# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The warm-up of an entry call by its call signature
(``aiter/ops/flydsl/call_warm_up.py``, ``call_signature.py``,
``aiter/aot/flydsl/call_replay.py``).

The unit tests need no GPU. The regression tests at the end replay the calls
the earlier, table-driven warm-up missed on a gfx950 device of 256 CUs, with
no GPU (``COMPILE_ONLY``, FakeTensors), into an empty cache, and then make
the callers' calls at a sweep of token counts: none may request an entry
that is not on disk, which is what ``AITER_FLYDSL_AOT_STRICT=1`` raises for
on a device (``tests/test_flydsl_strict_gate.py`` does that on one).
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import enum
import inspect
import json
import logging
import math
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from aiter.aot.flydsl import env as aot_env  # noqa: E402
from aiter.ops.flydsl import call_signature as cs  # noqa: E402
from aiter.ops.flydsl import call_warm_up as cw  # noqa: E402

_TEST_ENTRY = "test_entry"
_DEVICE = (("arch", "gfx950"), ("cu_num", 256))
_MAX_M = 1 << 20


def _plain(x, w, ids, scale=None, limit=None, mask=None, mode="a", handle=0, **more):
    return x


def _declare(fn, name=_TEST_ENTRY, **declared):
    """``fn`` as the entry ``name`` (a test declares one name many times)."""
    cw.ENTRIES.pop(name, None)
    declared.setdefault("tokens", ("x", "ids"))
    return cw.replayed_entry(name, **declared)(fn)


class _Warmed(list):
    """The signatures a test's warm-up was asked for, and what it answers."""

    outcome = "warmed up"


@pytest.fixture
def entry(monkeypatch):
    """A test entry (``tokens``: ``x`` and ``ids``) in a process that warms
    up, with the warm-up recorded instead of run."""
    for registry in ("ENTRIES", "_wrapped", "_sites"):
        monkeypatch.setattr(cw, registry, dict(getattr(cw, registry)))
    monkeypatch.setattr(cw, "_settled", {})
    monkeypatch.setattr(cw, "_replayed", [])
    monkeypatch.setattr(cw, "_reported", set())
    monkeypatch.setattr(cw, "_violations", [])
    _declare(_plain, maybe_tokens=("scale",))
    warmed = _Warmed()

    def warm_up_signatures(signatures):
        warmed.extend(signatures)
        return [warmed.outcome] * len(signatures)

    monkeypatch.setattr(cw, "warm_up_signatures", warm_up_signatures)
    monkeypatch.setattr(cw, "_ACTIVE", True)
    monkeypatch.setattr(cw, "_FAST", True)
    monkeypatch.setattr(cw, "_device_info", lambda: _DEVICE)
    for name in (
        aot_env.STRICT,
        aot_env.WARM_UP,
        aot_env.WARM_UP_SHAPES,
        aot_env.WARM_UP_MAX_M,
    ):
        monkeypatch.delenv(name, raising=False)
    return warmed


def _sig(name=_TEST_ENTRY, max_m=_MAX_M, **bound):
    return cs.capture(name, cw.ENTRIES[name], bound, _DEVICE, max_m)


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


def _round_trip(signature):
    """The signature as a replay process reads it from its file."""
    return cs.CallSignature.from_json(json.loads(json.dumps(signature.to_json())))


def _replayable(signature):
    return all(cs.replayable(spec) for _, spec in signature.args)


class _Color(enum.Enum):
    RED = 1


@dataclasses.dataclass
class _Ctx:
    width: int


# --- The signature -----------------------------------------------------------


def test_a_signature_is_every_argument_but_the_token_count(entry):
    base = _sig(**_call(5))
    assert base.m == 5
    assert base.key() == _sig(**_call(9)).key() == _sig(**_call(1)).key()
    assert base.digest() == _sig(**_call(9)).digest()
    # Every other argument is in it, also one no declaration names (``new``).
    w = torch.empty(8, 128, 64, dtype=torch.float8_e4m3fn)
    w.is_shuffled = True
    for change in (
        {"limit": 7.0},
        {"limit": 7},
        {"handle": True},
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
        {"new": [1, 2]},
        {"new": {"a": 1}},
        {"new": torch.bfloat16},
    ):
        changed = _sig(**_call(5, **change))
        assert changed.key() != base.key(), change
        assert changed.digest() != base.digest(), change
        assert _replayable(changed), change
    # A token-major activation scale follows M; a per-tensor one does not.
    per_token = _sig(**_call(5, scale=torch.empty(5, 1)))
    assert per_token.key() == _sig(**_call(9, scale=torch.empty(9, 1))).key()
    assert per_token.key() != _sig(**_call(5, scale=torch.empty(1))).key()
    # The token bound a replay goes up to is part of it.
    assert _sig(max_m=64, **_call(5)).digest() != base.digest()
    # A call of one token (a decode step, often a process's first call) is
    # the signature of a call of many: the token dimension is no dimension
    # of size 1, whatever its size in the call that was captured.
    for extra in (
        {},
        {"scale": torch.empty(1, 1)},
        {"x": torch.empty(1, 128, dtype=torch.bfloat16)[:, :64]},
    ):
        one = _sig(**_call(1, **extra))
        many = {k: v for k, v in extra.items()}
        if "scale" in many:
            many["scale"] = torch.empty(7, 1)
        if "x" in many:
            many["x"] = torch.empty(7, 128, dtype=torch.bfloat16)[:, :64]
        seven = _sig(**_call(7, **many))
        assert one.digest() == seven.digest(), extra
        assert cs.covers(one, seven) and cs.covers(seven, one), extra
    # What torch reports for the stride of one row says nothing of the
    # rows a call of more would have (``.t()`` of a column is contiguous).
    column = torch.empty(64, 1, dtype=torch.bfloat16).t()
    assert column.shape == (1, 64) and column.stride() == (1, 1)
    assert _sig(**_call(1, x=column)).digest() == _sig(**_call(7)).digest()
    # The stride of a dimension of size 1 is no part of a layout.
    w = torch.empty(8, 1, 64, dtype=torch.float8_e4m3fn)
    odd = w.as_strided(w.shape, (64, 7, 1))
    assert cs.covers(_sig(**_call(5, w=w)), _sig(**_call(5, w=odd)))


def test_a_signature_holds_nothing_that_changes_from_call_to_call(entry):
    """No address, no NaN that is unequal to itself, not the class a weight
    is passed as, not ``requires_grad``, no attribute a framework hangs on a
    tensor: the same call makes the same signature, in every rank."""
    one = _sig(**_call(4, limit=float("nan")))
    two = _sig(**_call(4, limit=float("nan")))
    assert one.key() == two.key() and hash(one.key()) == hash(two.key())
    assert one.digest() == two.digest()
    w = torch.empty(8, 128, 64)
    plain = _sig(**_call(4, w=w))
    frozen = torch.nn.Parameter(w, requires_grad=False)
    assert plain.key() == _sig(**_call(4, w=frozen)).key()
    assert plain.key() == _sig(**_call(4, w=torch.nn.Parameter(w))).key()
    tagged = torch.empty(8, 128, 64)
    tagged.weight_loader = lambda *a: None
    tagged.loader_of = threading.Lock()
    tagged.rank_of_this_process = 3
    assert plain.digest() == _sig(**_call(4, w=tagged)).digest()
    # A numpy scalar is its value.
    np = pytest.importorskip("numpy")
    assert (
        _sig(**_call(4, limit=np.float32(7.0))).key()
        == _sig(**_call(4, limit=7.0)).key()
    )
    # A mutable argument is read at every call.
    sizes = [1, 2]
    first = _sig(**_call(3, new=sizes)).key()
    sizes.append(3)
    assert _sig(**_call(3, new=sizes)).key() != first


def test_a_signature_is_json_and_reads_back_the_same(entry):
    w = torch.empty(8, 64, 128, dtype=torch.float8_e4m3fn).transpose(1, 2)
    w.is_shuffled = True
    w.aiter_shuffle_layout = (16, 16)
    signature = _sig(
        **_call(
            7,
            w=w,
            x=torch.empty(7, 128, dtype=torch.bfloat16)[:, :64],
            limit=float("nan"),
            mode="b",
            new=_Color.RED,
            more=(1, 2.5, None, "s", [torch.int32]),
            options={"k": 1},
        )
    )
    text = json.dumps(signature.to_json())
    assert "pickle" not in text and "\\u0080" not in text
    read = _round_trip(signature)
    assert read == signature and read.key() == signature.key()
    assert cs.covers(read, signature) and cs.covers(signature, read)
    assert [k for k, _ in dict(read.args)["w"].attrs] == [
        "aiter_shuffle_layout",
        "is_shuffled",
    ]
    assert read.digest() == signature.digest()
    # A file of another format is refused, not guessed at.
    with pytest.raises(ValueError):
        cs.CallSignature.from_json({**signature.to_json(), "format": 0})
    # The digest holds every field of a tensor's spec, also those its short
    # form leaves out (the order of its dimensions).
    plain = torch.empty(8, 64, 64, dtype=torch.float8_e4m3fn)
    swapped = torch.empty(8, 64, 64, dtype=torch.float8_e4m3fn).transpose(1, 2)
    one, two = _sig(**_call(3, w=plain)), _sig(**_call(3, w=swapped))
    assert repr(dict(one.args)["w"]) == repr(dict(two.args)["w"])
    assert one.key() != two.key() and one.digest() != two.digest()


def test_a_value_outside_the_closed_set_is_no_warm_up(entry, monkeypatch):
    """What a signature holds is a closed set of kinds, each written and
    remade by its own code: anything else (an object, a closure, a
    dataclass, bytes) makes the call one that is not replayed, never one
    that is remade by reflection."""
    from aiter.ops.flydsl import aot_warm_up

    for value in (
        threading.Lock(),
        lambda: 1,
        _Ctx(4),
        b"raw",
        {1: 2},
        (1, threading.Lock()),
        {"k": _Ctx(1)},
    ):
        signature = _sig(**_call(2, group=value))
        assert not _replayable(signature), value
        assert isinstance(_round_trip(signature), cs.CallSignature)
        with pytest.raises(cs.Unreplayable):
            cs.remake_call(signature, 3)
    monkeypatch.setattr(aot_warm_up, "_replay_device", lambda what: ("gfx950", 256))
    monkeypatch.setattr(cw, "_replay", lambda *a: pytest.fail("replayed"))
    assert cw._pending(signature) == (aot_warm_up.SKIPPED, None)
    # An argument an entry declares opaque when set: no replay of that call.
    _declare(_plain, opaque_when_set=("mask",))
    assert _replayable(_sig(**_call(3)))
    assert not _replayable(_sig(**_call(3, mask=torch.empty(4))))


def test_a_call_binds_the_same_however_it_is_spelt(entry):
    binder = cs.Binder(_plain)
    x, w, ids = torch.empty(3, 64), torch.empty(8, 8), torch.empty(3, 4)
    spelt = [
        binder.bind((x, w, ids), {}),
        binder.bind((x,), {"w": w, "ids": ids, "mode": "a"}),
        binder.bind((), {"x": x, "w": w, "ids": ids, "limit": None}),
    ]
    assert len({_sig(**bound).key() for bound in spelt}) == 1
    # Every parameter is bound, defaults applied: one added to an entry
    # later is in the signature without any declaration.
    assert set(spelt[0]) == set(inspect.signature(_plain).parameters) - {"more"}
    with pytest.raises(cs.Unreplayable):
        binder.bind((x,) * 9, {})


def test_the_replay_remakes_the_call_at_any_token_count(entry):
    w = torch.empty(8, 64, 128, dtype=torch.float8_e4m3fn).transpose(1, 2)
    w.is_shuffled = True
    padded = torch.empty(7, 128, dtype=torch.bfloat16)[:, :64]
    odd = torch.empty(8 * 4 + 1, dtype=torch.int32)[1:].view(8, 4)[:7]
    signature = _sig(
        **_call(7, w=w, x=padded, ids=odd, mode="b", new=_Color.RED, limit=2.5)
    )
    call = cs.remake_call(_round_trip(signature), 33)
    assert call["x"].shape == (33, 64) and call["x"].stride() == (128, 1)
    assert call["ids"].shape == (33, 4) and call["ids"].is_contiguous()
    assert call["ids"].data_ptr() % 16 == odd.data_ptr() % 16 == 4
    assert call["w"].shape == w.shape and call["w"].stride() == w.stride()
    assert call["w"].dtype == w.dtype and call["w"].is_shuffled is True
    assert call["mode"] == "b" and call["new"] is _Color.RED
    assert call["limit"] == 2.5 and call["mask"] is None and call["handle"] == 0
    assert cs.remake_call(signature, 0)["x"].shape == (0, 64)
    # A pybind11 enum is remade by its value.
    from aiter import ActivationType

    spec = cs.spec_of(ActivationType.Silu)
    assert cs.remake(cs.from_json(json.loads(json.dumps(cs.to_json(spec))))) == (
        ActivationType.Silu
    )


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
            assert cs.remake_call(signature, m)["ids"].shape == (pad(m, q), 4)
            assert cs.covers(signature, _sig(**call(m, q))), (q, m)
        assert not cs.covers(signature, _sig(**_call(3 * q + 1)))
    # At a multiple of the block the rows say nothing of the padding: the
    # next call that shows it is another signature, whose replay covers both.
    exact = _sig(**call(32, 32))
    assert dict(exact.args)["ids"].token_pad == 1
    padded = _sig(**call(8, 32))
    assert not cs.covers(exact, padded) and cs.covers(padded, _sig(**call(32, 32)))
    # An entry that knows the block declares it: nothing is left open.
    _declare(_plain, pads=(("ids", 32),))
    exact, padded = _sig(**call(32, 32)), _sig(**call(8, 32))
    assert dict(exact.args)["ids"].token_pad == 32
    assert exact.digest() == padded.digest() == _sig(**call(1, 32)).digest()
    with pytest.raises(TypeError, match="padding of w"):
        _declare(_plain, pads=(("w", 2),))


def test_a_flat_token_argument_has_its_tokens_in_every_leading_dimension(entry):
    """``[..., K]`` activations a GEMM flattens: M is the product of the
    leading dimensions, however a caller splits it."""
    _declare(_plain, flat=("x",))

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
    remade = cs.remake_call(_round_trip(base), 33)
    assert remade["x"].shape == (33, 1, 64) and remade["ids"].shape == (33, 4)
    assert cs.covers(base, _sig(**call(4, 4)))
    short = call(4, 4)
    short["ids"] = short["ids"][:15]
    assert not cs.covers(base, _sig(**short))


def _hook(**kwargs):
    return "stood in"


def test_a_caller_s_hook_is_stood_in_for(entry):
    """A closure of the caller's no replay can remake (``_stage2_override``):
    the signature says that it is set, and the replay passes the entry's
    stand-in."""

    def hooked(x, w, ids, hook=None):
        return x

    _declare(hooked, stand_ins=(("hook", f"{__name__}:_hook"),))
    base = dict(x=torch.empty(4, 8), w=torch.empty(8, 8), ids=torch.empty(4, 2))
    one = _sig(**base, hook=lambda **kw: 1)
    two = _sig(**base, hook=lambda **kw: 2)
    assert one.key() == two.key() != _sig(**base, hook=None).key()
    assert _replayable(one)
    assert cs.remake_call(_round_trip(one), 3)["hook"] is _hook
    assert cs.remake_call(_sig(**base, hook=None), 3)["hook"] is None


def test_a_multiple_of_the_token_count_follows_it(entry, tmp_path):
    """An item a caller sets to a multiple of M (``_config_shape=(topk * M,
    1)``, the config of the repeated input) is that multiple in the
    signature: one signature serves every M, and a replay at M passes the
    multiple of it. A value that is no multiple of M is the signature's."""
    from aiter.aot.flydsl import call_replay

    def scaled(x, w, ids, shape=None):
        return x

    _declare(scaled, scaled=(("shape", 0),))

    def call(m, shape):
        return {
            "x": torch.empty(m, 8),
            "w": torch.empty(8, 8),
            "ids": torch.empty(m, 2),
            "shape": shape,
        }

    one = _sig(**call(4, (16, 1)))
    assert one.key() == _sig(**call(7, (28, 1))).key()
    assert cs.covers(one, _sig(**call(7, (28, 1))))
    assert cs.remake_call(_round_trip(one), 9)["shape"] == (36, 1)
    assert call_replay._factors(_round_trip(one)) == {4}
    table = tmp_path / "tuned.csv"
    table.write_text("token,kernelName1\n1000,k\n")
    # A row tuned at 1000 tokens of 4 * M changes rows at M = 250.
    assert 250 not in call_replay.token_points(None, 1 << 16, tables=[table])
    points = call_replay.token_points(None, 1 << 16, tables=[table], factors={4})
    assert {249, 250, 251} <= set(points)
    fixed = _sig(**call(5, (16, 1)))
    assert cs.remake_call(fixed, 9)["shape"] == (16, 1)
    assert not cs.covers(one, fixed)
    assert cs.remake_call(_sig(**call(0, (0, 1))), 3)["shape"] == (0, 1)
    assert cs.remake_call(_sig(**call(4, None)), 3)["shape"] is None


# --- The declarations ----------------------------------------------------------


def test_a_declaration_names_only_parameters_the_entry_has(entry):
    """A parameter an entry declares and does not have (a rename) would
    leave M unread and the call replayed at one token count: refused where
    the entry is declared, at import."""

    def renamed(activations, w, ids):
        return activations

    with pytest.raises(TypeError, match="declares x"):
        _declare(renamed)
    for field in ("flat", "maybe_tokens", "opaque_when_set"):
        with pytest.raises(TypeError, match="gone"):
            _declare(_plain, **{field: ("gone",)})
    with pytest.raises(TypeError, match="gone"):
        _declare(_plain, stand_ins=(("gone", "m:f"),))
    with pytest.raises(TypeError, match="gone"):
        _declare(_plain, scaled=(("gone", 0),))
    with pytest.raises(TypeError, match="no token parameter"):
        _declare(_plain, tokens=())
    # A name is one function's.
    _declare(_plain)
    with pytest.raises(ValueError, match="is taken"):
        cw.replayed_entry(_TEST_ENTRY, tokens=("ids",))(renamed)


def _decorated(path: pathlib.Path) -> set:
    """The entry names ``path`` declares by decorator."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and getattr(
                    decorator.func, "id", getattr(decorator.func, "attr", None)
                ) in ("replayed_entry", "replayed_instance"):
                    names.add(decorator.args[0].value)
    return names


def test_every_entry_is_declared_where_it_is_defined():
    """Each entry is declared by the decorator on the function its callers
    call, with parameters that function has; and the list of modules that
    define entries is the modules of the tree that do."""
    pytest.importorskip("aiter.fused_moe")
    declared = cw.entries()
    assert len(declared) >= 14
    for name, entry in declared.items():
        target = cw.target_of(name)
        assert getattr(target, "__wrapped_entry__", None) == name
        fn = target.__init__ if entry.kind == "instance" else target
        parameters = inspect.signature(inspect.unwrap(fn)).parameters
        assert set(entry.parameters()) <= set(parameters), name
        if entry.kind == "call":
            assert entry.tokens, name
        for target_name in (entry.prepare, entry.context, entry.load):
            assert target_name is None or callable(cs.resolve(target_name)), name
        for _, stand_in in entry.stand_ins:
            assert callable(cs.resolve(stand_in)), name
        assert entry.switch in aot_env.WARM_UP_ENV, name
    in_tree = {}
    for path in (_REPO_ROOT / "aiter").rglob("*.py"):
        if path.name in ("call_warm_up.py", "gemm_op_common.py"):
            continue
        names = _decorated(path)
        if names:
            module = ".".join(path.relative_to(_REPO_ROOT).with_suffix("").parts)
            in_tree[module] = names
    assert set(in_tree) == set(cw.ENTRY_MODULES)
    try:
        import mori  # noqa: F401
    except ImportError:
        in_tree.pop("aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2")
    assert set().union(*in_tree.values()) == set(declared)


def _host_sources():
    for tree in ("aiter/fused_moe.py", "aiter/fhmoe.py", "aiter/tuned_gemm.py"):
        yield _REPO_ROOT / tree
    for tree in ("aiter/moev2", "aiter/ops"):
        for path in (_REPO_ROOT / tree).rglob("*.py"):
            if "triton" not in path.parts:
                yield path


# What host code calls a weight (or its scale) where it reads a tag off it.
_WEIGHT_NAME = re.compile(r"^(w|t|B|src|W[A-Z]?|w[12]?(_scale)?|\w*weight\w*)$")


def test_the_tensor_attributes_host_code_reads_are_in_the_signature():
    """A tag on a weight that host code reads to pick kernels
    (``getattr(w1, "is_shuffled", False)``) must be an attribute the
    signature holds (``TENSOR_ATTRS``); and each of those is one host code
    reads."""
    read = set()
    for path in _host_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) in ("getattr", "hasattr")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _WEIGHT_NAME.match(ast.unparse(node.args[0]).rpartition(".")[2])
                and not hasattr(torch.Tensor, node.args[1].value)
            ):
                read.add(node.args[1].value)
    assert read == set(cs.TENSOR_ATTRS), read ^ set(cs.TENSOR_ATTRS)


# The tuned-table lookups that pick a FlyDSL kernel, and for each place one
# is called from (file, enclosing function) what covers it: the entries it
# is beneath (in that file: checked by the calls of the file), or why it
# needs none. A lookup called from a new place fails the test below until
# it is entered here: a caller beneath no entry is not warmed up.
_LOOKUPS = {
    "get_CKGEMM_config",
    "get_GEMM_config_with_quant_type",
    "get_mxscale_bpreshuffle_config",
    "_get_mxfp8_bpreshuffle_config",
    "get_mxfp8_gemm_config",
    "get_GEMM_config",
    "_a4w4_mxscale_config",
    "lookup_mxscale_bmm_config",
    "get_GEMM_A16W16_config",
    "get_2stage_cfgs",
    "_find_grouped_config",
}
_PREDICATE = "a predicate: looks a row up, launches nothing"
_OTHER = "another backend's kernels (asm, CK, OPUS): no FlyDSL launch"
_LOOKUP_SITES = {
    ("aiter/fhmoe.py", "_supports_fhmoe_config"): _PREDICATE,
    ("aiter/fhmoe.py", "_supports_mxfp8_fhmoe_config"): _PREDICATE,
    ("aiter/fused_moe.py", "fused_moe_2stages"): ("fused_moe_impl", "fused_moe_router"),
    ("aiter/fused_moe.py", "fused_moe_router"): ("fused_moe_router",),
    ("aiter/fused_moe.py", "fused_moe_router_supported"): _PREDICATE,
    ("aiter/fused_moe_dp_shared_expert.py", "fused_moe_2stages"): _OTHER,
    ("aiter/fused_moe_dp_shared_expert.py", "fused_moe_dp_share_expert"): _OTHER,
    (
        "aiter/ops/batched_gemm_op_a8w8.py",
        "_batched_gemm_a8w8_mxscale_bpreshuffle_impl",
    ): ("batched_gemm_a8w8_mxscale_bpreshuffle",),
    ("aiter/ops/batched_gemm_op_a8w8.py", "_fused_quant_tuned_kernel"): (
        "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant",
    ),
    # Beneath fused_moe_impl (aiter/fused_moe.py); the gfx1250 MegaMoE that
    # also calls it is no entry (docs/flydsl_aot_cache.md, "Not replayed").
    ("aiter/ops/flydsl/grouped_moe_gfx1250.py", "resolve_tdm_tiles"): (
        "another file's entry: fused_moe_impl"
    ),
    # MegaMoEV2.forward(shared_in=...): inside the instance's signature for
    # strict mode, but picked per call by the rows of shared_in, which the
    # constructor's signature does not hold: built at its first launch.
    ("aiter/ops/flydsl/kernels/mega_moe/v41_shared_expert.py", "dense_kernel_ksplit"): (
        "not warmed up: the kernel follows shared_in's rows, a forward argument"
    ),
    ("aiter/ops/gemm_op_a4w4.py", "gemm_a4w4"): ("gemm_a4w4",),
    ("aiter/ops/gemm_op_a8w8.py", "_abpreshuffle_config_from_bpreshuffle"): (
        "gemm_a8w8_blockscale_abpreshuffle",
    ),
    ("aiter/ops/gemm_op_a8w8.py", "_bpreshuffle_config"): (
        "gemm_a8w8_bpreshuffle",
        "gemm_a8w8_bpreshuffle_splitk_deferred",
    ),
    ("aiter/ops/gemm_op_a8w8.py", "_gemm_a8w8_blockscale_bpreshuffle_native"): (
        "gemm_a8w8_blockscale_bpreshuffle",
    ),
    ("aiter/ops/gemm_op_a8w8.py", "_gemm_a8w8_blockscale_native"): (
        "gemm_a8w8_blockscale",
    ),
    ("aiter/ops/gemm_op_a8w8.py", "_gemm_mxscale_bpreshuffle"): (
        "gemm_a8w8_blockscale_bpreshuffle",
    ),
    # The gfx1250 asm GEMMs; their split-K reduce is FlyDSL's, through the
    # AOT cache (built at its first launch, loaded by the next process).
    ("aiter/ops/gemm_op_a8w8.py", "_resolve_mxfp8_gemm_config"): _OTHER,
    ("aiter/ops/gemm_op_a8w8.py", "gemm_a8w8_ASM"): _OTHER,
    ("aiter/ops/gemm_op_a8w8.py", "gemm_a8w8_CK"): _OTHER,
    ("aiter/ops/gemm_op_a8w8.py", "gemm_a8w8_blockscale_abpreshuffle"): (
        "gemm_a8w8_blockscale_abpreshuffle",
    ),
    ("aiter/ops/gemm_op_a8w8.py", "gemm_a8w8_mxfp8_bpreshuffle"): (
        "gemm_a8w8_mxfp8_bpreshuffle",
    ),
    # Public query of the 8-wave row; the pre-shuffled path also runs it to
    # pick its kernel (_gemm_mxscale_bpreshuffle_preshuffled).
    ("aiter/ops/gemm_op_a8w8.py", "mxscale_bpreshuffle_8wave_kernel"): (
        "gemm_a8w8_blockscale_bpreshuffle",
    ),
    ("aiter/ops/opus/policy.py", "resolve_a8w8_mxscale_bmm_plan"): _OTHER,
    ("aiter/tuned_gemm.py", "_gemm_a16w16"): ("gemm_a16w16",),
}


def _calls_by_function(tree) -> dict:
    """{function name: the names it calls} of a module (methods by name)."""
    calls: dict = {}

    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside = function or child.name  # a nested one is its outer's
                calls.setdefault(inside, set())
            if isinstance(child, ast.Call) and function is not None:
                name = getattr(child.func, "id", getattr(child.func, "attr", None))
                if name:
                    calls[function].add(name)
            walk(child, inside)

    walk(tree, None)
    return calls


def test_every_tuned_lookup_is_beneath_an_entry_or_says_why_not():
    """The reverse of "every entry is declared": every place a tuned-table
    lookup that picks a FlyDSL kernel is called from is beneath a declared
    entry (reached from the entry's function by the calls of its file), or
    is listed with the reason it needs none."""
    pytest.importorskip("aiter.fused_moe")
    declared = cw.entries()
    sites, graphs = set(), {}
    for path in sorted((_REPO_ROOT / "aiter").rglob("*.py")):
        relative = str(path.relative_to(_REPO_ROOT))
        if relative.startswith("aiter/aot/"):
            continue  # the replays themselves
        graphs[relative] = calls = _calls_by_function(ast.parse(path.read_text()))
        for function, called in calls.items():
            if called & _LOOKUPS:
                sites.add((relative, function))
    assert sites == set(_LOOKUP_SITES), sites ^ set(_LOOKUP_SITES)
    for (relative, function), covered in _LOOKUP_SITES.items():
        if isinstance(covered, str):
            continue
        for name in covered:
            entry = declared[name]
            assert entry.module.replace(".", "/") + ".py" == relative, (name, relative)
            reached, frontier = set(), {entry.qualname}
            while frontier:
                reached |= frontier
                frontier = {
                    callee
                    for caller in frontier
                    for callee in graphs[relative].get(caller, ())
                } - reached
            assert function in reached, f"{function} is not beneath the entry {name}"


def test_torch_compile_traces_through_an_entry_without_a_graph_break(entry):
    """Real dynamo, not a patched ``is_compiling``: an entry that is no
    custom op is traced through its wrapper (the frame it sets and takes
    down) in one graph, also with ``fullgraph=True``; nothing is warmed up
    for the trace, and no frame is left behind."""
    import torch._dynamo as dynamo

    def body(x, w, ids):
        return (x @ w.t()) * 2 + ids.sum()

    wrapped = _declare(body)

    def model(x, w, ids):
        return wrapped(x, w, ids) + 1

    x, w = torch.randn(4, 8), torch.randn(3, 8)
    ids = torch.ones(4, 2, dtype=torch.int32)
    expected = model(x, w, ids)
    try:
        explained = dynamo.explain(model)(x, w, ids)
        assert explained.graph_break_count == 0, explained.break_reasons
        assert explained.graph_count == 1
        for fullgraph in (False, True):
            dynamo.reset()
            compiled = torch.compile(model, backend="eager", fullgraph=fullgraph)
            for _ in range(2):
                assert torch.equal(compiled(x, w, ids), expected)
    finally:
        dynamo.reset()
    assert cw._local.call is None and not entry


_FIRST_CALL_COMPILED = r"""
import sys, torch
import torch._dynamo as dynamo
import aiter.ops.flydsl.call_warm_up as cw

assert cw._ACTIVE is None, cw._ACTIVE  # no entry call yet in this process

def body(x, w, ids):
    return (x @ w.t()) * 2 + ids.sum()

wrapped = cw.replayed_entry("first_call_compiled", tokens=("x", "ids"))(body)

def model(x, w, ids):
    return wrapped(x, w, ids) + 1

x, w = torch.randn(4, 8), torch.randn(3, 8)
ids = torch.ones(4, 2, dtype=torch.int32)
explained = dynamo.explain(model)(x, w, ids)
assert explained.graph_break_count == 0, explained.break_reasons
dynamo.reset()
compiled = torch.compile(model, backend="eager", fullgraph=True)
out = compiled(x, w, ids)
assert torch.equal(out, (x @ w.t()) * 2 + ids.sum() + 1)
assert cw._ACTIVE is None, cw._ACTIVE  # the trace did not activate it
# An eager call after it activates it as usual; the compiled model is not
# recompiled for it (it guards on none of the module's state).
model(x, w, ids)
counters = dynamo.utils.counters["stats"]["unique_graphs"]
compiled(x, w, ids)
assert dynamo.utils.counters["stats"]["unique_graphs"] == counters
print("ok")
"""


@pytest.mark.parametrize("warm_up", ["1", "0"])
def test_a_process_first_entry_call_under_torch_compile_fullgraph(warm_up):
    """A process whose first entry call is one torch.compile traces (a model
    compiled before any eager call): one graph, also with ``fullgraph=True``,
    with the warm-up on or off. Its own process: the switches are read at a
    process's first entry call."""
    env = dict(
        os.environ, AITER_FLYDSL_AOT_WARM_UP=warm_up, AITER_FLYDSL_AOT_STRICT="0"
    )
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_CALL_COMPILED],
        env=env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), (
        done.stdout[-2000:] + done.stderr[-4000:]
    )


# --- Frames: where a call is warmed up ---------------------------------------


def test_a_call_is_warmed_up_where_a_launch_misses_not_where_it_is_made(
    entry, monkeypatch
):
    """Every launch passes the wrapper: it makes no signature. The launch
    that is about to build asks for the warm-up of the call it is part of."""
    made = []
    capture = cs.capture
    monkeypatch.setattr(cw, "capture", lambda *a: made.append(1) or capture(*a))
    launches = []

    def body(x, w, ids, **kw):
        return [cw.warm_up_launch() for _ in range(launches[-1])]

    call = _declare(body)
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
    # Outside any entry call a launch is part of none.
    assert cw.warm_up_launch() is None
    # Nor is a call torch.compile traces warmed up.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert call(torch.empty(3, 8), w, torch.empty(3, 2)) == [None] * 3
    assert len(entry) == 1


def test_a_process_that_does_not_warm_up_calls_straight_through(entry, monkeypatch):
    """A replay process, and one with the warm-up and strict mode both off
    at its first entry call, note nothing and do not touch FlyDSL; the
    switches are read again on ``reconfigure``."""
    from flydsl.compiler import jit_function

    from aiter.ops.flydsl import aot_warm_up

    seen = []
    call = _declare(lambda x, w, ids: seen.append(cw._local.call))
    args = (torch.empty(3, 8), torch.empty(8, 8), torch.empty(3, 2))
    trace = inspect.getattr_static(jit_function.JitFunction, "_trace")
    cw.unwatch_flydsl()
    try:
        monkeypatch.setenv(aot_env.WARM_UP, "0")
        cw.reconfigure()
        call(*args)
        assert seen == [None] and cw._ACTIVE is False and not cw._FAST
        assert inspect.getattr_static(jit_function.JitFunction, "_trace") is trace
        # Strict mode alone makes it note its calls, and watch FlyDSL.
        monkeypatch.setenv(aot_env.STRICT, "1")
        call(*args)
        assert seen[-1] is None  # read at the first call only
        cw.reconfigure()
        call(*args)
        assert seen[-1] is not None and cw._ACTIVE is True and cw._FAST
        assert inspect.getattr_static(jit_function.JitFunction, "_trace") is not trace
        # A replay process never does.
        monkeypatch.setenv(aot_env.REPLAY, "1")
        cw.reconfigure()
        call(*args)
        assert seen[-1] is None and not aot_warm_up.enabled()
    finally:
        cw.unwatch_flydsl()
        cw.reconfigure()


@contextlib.contextmanager
def _inside(signature):
    outer = cw._local.call
    cw._local.call = cw._inside(signature)
    try:
        yield
    finally:
        cw._local.call = outer


def test_the_outermost_entry_call_is_the_one_warmed_up(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    held = []

    def inner_body(x, w, ids, **kw):
        held.append(cw.warm_up_launch())
        return x

    inner = _declare(inner_body, name="test_inner")
    outer = _declare(lambda x, w, ids, **kw: inner(x[:2], w, ids[:2], **kw))
    w = torch.empty(8, 8)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert [s.m for s in entry] == [3] and held[0].m == 3
    assert held[0].entry == _TEST_ENTRY
    # An entry call that is not warmed up leaves its inner entries theirs.
    seen = []

    def warm_up_signatures(signatures):
        seen.append(signatures[0].m)
        return [aot_warm_up.SKIPPED if len(seen) == 1 else aot_warm_up.WARMED_UP]

    monkeypatch.setattr(cw, "warm_up_signatures", warm_up_signatures)
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert seen == [3, 2] and held[1].m == 2 and held[1].entry == "test_inner"
    # One whose replay failed: that of the call inside it would fail too.
    del seen[:]
    monkeypatch.setattr(
        cw,
        "warm_up_signatures",
        lambda s: seen.append(s[0].m) or [aot_warm_up.FAILED],
    )
    outer(torch.empty(3, 8), w, torch.empty(3, 2))
    assert seen == [3] and held[2] is None
    del held[2]
    # A method of a warmed-up instance: the entry calls it makes come first.
    monkeypatch.setattr(cw, "warm_up_signatures", lambda s: ["warmed up"])
    method = _sig(**_call(9))
    with _inside(method):
        assert cw.warm_up_launch() is method
        inner(torch.empty(4, 8), w, torch.empty(4, 2))
    assert held[2].m == 4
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

    wrapped = _declare(body)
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

    assert _declare(inside)(x, torch.empty(8, 8), ids)
    assert seen == [None]
    # A warm-up that raises is no error of the launch's: it builds.
    wrapped = _declare(body)
    monkeypatch.setattr(cw, "warm_up_signatures", lambda *a, **k: 1 / 0)
    assert wrapped(x, torch.empty(8, 8), ids) is None
    monkeypatch.setattr(cw, "capture", lambda *a: 1 / 0)
    assert wrapped(x, torch.empty(8, 8), ids) is None


def test_a_warm_up_under_way_is_not_asked_again_by_its_own_launch(entry, monkeypatch):
    again = []

    def reentrant(signatures):
        again.append(cw.warm_up_launch())
        return ["warmed up"]

    monkeypatch.setattr(cw, "warm_up_signatures", reentrant)
    wrapped = _declare(lambda x, w, ids: cw.warm_up_launch())
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    assert wrapped(x, torch.empty(8, 8), ids).m == 4
    assert again == [None] and cw._local.busy is False
    # ``settle=False`` (a caller under a lock a replay waits for) reads only.
    quiet = _declare(
        lambda x, w, ids: (cw.warm_up_launch(settle=False), cw.warm_up_launch())
    )
    first, second = quiet(x, torch.empty(8, 8), ids)
    assert first is None and second.m == 4 and len(again) == 2


def test_an_instance_is_warmed_up_when_it_is_made(entry, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    cw.ENTRIES.pop("test_instance", None)

    @cw.replayed_instance("test_instance", normalize=(("rank", 0),))
    class Model:
        def __init__(self, *, width, rank=0):
            self.inside = cw.warm_up_launch(settle=False)

        def forward(self):
            return cw.warm_up_launch(settle=False)

        def _private(self):
            return cw.warm_up_launch(settle=False)

        # Aliases bound in the class body are methods as any other.
        forward_bf16 = forward
        __call__ = forward

    one = Model(width=4, rank=3)
    assert len(entry) == 1 and dict(entry[0].args)["rank"] == cs.IntSpec(0)
    assert cw.ENTRIES["test_instance"].qualname.endswith("Model")
    assert one.inside is one._flydsl_call_signature
    for method in (one.forward, one.forward_bf16, one):
        assert method() is one._flydsl_call_signature and cw._local.call is None
    assert one._private() is None  # reached through a public method only
    # One that is not warmed up has no signature: its methods are not held.
    entry.outcome = aot_warm_up.SKIPPED
    two = Model(width=8)
    assert two.inside is None and two.forward() is None
    assert not hasattr(two, "_flydsl_call_signature")
    # One made inside a warmed-up entry call is warmed up all the same: its
    # methods launch after that call.
    entry.outcome = "warmed up"
    made = []

    def body(x, w, ids):
        outer = cw.warm_up_launch()
        made.append(Model(width=16))
        return outer

    outer = _declare(body)(torch.empty(4, 8), torch.empty(8, 8), torch.empty(4, 2))
    assert outer.entry == _TEST_ENTRY and made[0].inside is outer
    assert made[0].forward().entry == "test_instance"
    # The class with its constructor's arguments names the same signature,
    # without making an instance.
    [signature] = cw.signatures_of([(Model, (), dict(width=4, rank=5))])
    assert signature.key() == one._flydsl_call_signature.key()
    # So does a function that makes one (a model's builder): it is run as
    # far as the constructor, which is neither run nor warmed up there.
    made.clear()
    before = len(entry)

    def build(width):
        made.append(Model(width=width, rank=2))

    [signature] = cw.signatures_of([(build, (4,))])
    assert signature.key() == one._flydsl_call_signature.key()
    assert not made and len(entry) == before and cw._local.collecting is None


# --- Strict mode, and what a launch that builds is told ------------------------


@pytest.fixture
def logged():
    records = []
    handler = logging.Handler(logging.INFO)
    handler.emit = records.append
    cw.logger.addHandler(handler)
    yield records
    cw.logger.removeHandler(handler)


def _warnings(records):
    return [r.getMessage() for r in records if r.levelno >= logging.WARNING]


def test_strict_mode_raises_at_a_build_inside_a_warmed_up_call(entry, monkeypatch):
    signature = _sig(**_call(4, limit=7.0))
    cw.check_launch("kernel_a", "AOT cache miss of")  # outside any entry call
    with _inside(signature):
        cw.check_launch("kernel_a", "AOT cache miss of")  # strict mode is off
        monkeypatch.setenv(cw.STRICT_ENV, "yes")
        with pytest.raises(cw.StrictCompileError) as error:
            cw.check_launch("kernel_a", "AOT cache miss of")
    message = str(error.value)
    assert "kernel_a" in message and "limit=7.0" in message
    assert "x=Tensor[M,64]" in message and "arch=gfx950" in message
    assert cw.violations() == [("kernel_a", signature)]
    # A call that is not warmed up is held to nothing.
    entry.outcome = "skipped"
    wrapped = _declare(lambda x, w, ids: cw.check_launch("kernel_b", "JIT compile of"))
    wrapped(torch.empty(4, 64), torch.empty(8, 8), torch.empty(4, 4))
    assert len(cw.violations()) == 1


def test_a_build_at_a_launch_is_never_silent(entry, monkeypatch, logged):
    """Without strict mode: a kernel built inside a warmed-up call is one
    the replay missed, and a kernel built under no warmed-up call is one no
    warm-up builds. A WARNING names each once, with where it was launched
    from."""
    monkeypatch.delenv(aot_env.RUNTIME_BUILD, raising=False)
    monkeypatch.delenv(aot_env.REPLAY, raising=False)
    monkeypatch.delenv("AITER_FLYDSL_AOT_CACHE", raising=False)
    signature = _sig(**_call(4))
    with _inside(signature):
        for _ in range(3):
            cw.check_launch("kernel_a", "AOT cache miss of", build=False)
    [missed] = _warnings(logged)
    assert "kernel_a" in missed and "did not build it" in missed
    assert f"{pathlib.Path(__file__).name}:" in missed and "test_a_build_at" in missed
    del logged[:]
    # Under no entry: a build is named, once a kernel; a mere trace (which
    # every process makes of a kernel that goes through no cache) is not.
    for _ in range(3):
        cw.check_launch("kernel_b", "JIT compile of")
        cw.check_launch("kernel_c", "JIT trace of", build=False)
    [unwarmed] = _warnings(logged)
    assert "kernel_b" in unwarmed and "under no replayed entry" in unwarmed
    assert "test_a_build_at" in unwarmed
    del logged[:]
    # Inside an entry call that is not warmed up: named with that entry.
    entry.outcome = "skipped"
    _declare(lambda x, w, ids: cw.check_launch("kernel_d", "JIT compile of"))(
        torch.empty(4, 64), torch.empty(8, 8), torch.empty(4, 4)
    )
    [skipped] = _warnings(logged)
    assert "kernel_d" in skipped and f"inside a {_TEST_ENTRY} call" in skipped
    del logged[:]
    # With the warm-up switched off (for the process, or for the entry the
    # launch is inside of) there is nothing to say.
    monkeypatch.setenv(aot_env.WARM_UP_SHAPES, "0")
    _declare(lambda x, w, ids: cw.check_launch("kernel_e", "JIT compile of"))(
        torch.empty(4, 64), torch.empty(8, 8), torch.empty(4, 4)
    )
    monkeypatch.setenv(aot_env.WARM_UP, "0")
    cw.check_launch("kernel_f", "JIT compile of")
    assert not _warnings(logged)


# --- Watching FlyDSL ---------------------------------------------------------


@pytest.fixture
def unwatched():
    cw.unwatch_flydsl()
    yield
    cw.unwatch_flydsl()


def test_the_pinned_flydsl_has_what_is_watched(unwatched):
    """The two functions of FlyDSL a launch that builds passes: there, and
    callable, in the FlyDSL this aiter pins (an update that moves one fails
    here, not as an unwatched process in the field)."""
    targets = cw.watch_targets()
    assert [(owner.__name__, attr) for owner, attr, _, _ in targets] == [
        ("JitFunction", "_trace"),
        ("MlirCompiler", "compile"),
    ]
    assert cw.watch_flydsl() is None and cw.watch_flydsl() is None  # once


def test_watching_flydsl_passes_every_argument_through(entry, monkeypatch, unwatched):
    """The wrappers assume nothing of FlyDSL's signatures: a parameter it
    adds reaches it, a classmethod stays one, the result comes back."""
    from flydsl.compiler import jit_function

    calls = []

    def trace(self, *args, **kwargs):
        calls.append(("trace", self, args, kwargs))
        return "traced"

    def compile_(cls, *args, **kwargs):
        calls.append(("compile", cls, args, kwargs))
        return "compiled"

    monkeypatch.setattr(jit_function.JitFunction, "_trace", trace)
    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(compile_))
    assert cw.watch_flydsl() is None
    kernel = SimpleNamespace(func=_plain)
    watched = jit_function.JitFunction._trace
    assert watched(kernel, 1, 2, execute=True, added_in_a_later_flydsl=3) == "traced"
    assert calls[-1] == (
        "trace",
        kernel,
        (1, 2),
        {"execute": True, "added_in_a_later_flydsl": 3},
    )
    compiler = jit_function.MlirCompiler

    class Sub(compiler):
        pass

    assert Sub.compile("asm", "positional", func_name="k", new=1) == "compiled"
    assert calls[-1] == (
        "compile",
        Sub,
        ("asm", "positional"),
        {"func_name": "k", "new": 1},
    )
    assert isinstance(inspect.getattr_static(compiler, "compile"), classmethod)
    # A call FlyDSL shapes otherwise is still named, by its target.
    assert cw._kernel_name("JIT compile of", (), {}) == "(compile)"
    assert cw._kernel_name("JIT trace of", (kernel,), {}) == "_plain"
    cw.unwatch_flydsl()
    assert inspect.getattr_static(jit_function.JitFunction, "_trace") is trace


def test_a_flydsl_that_cannot_be_watched_is_said_so(
    entry, monkeypatch, unwatched, logged
):
    """With a target gone nothing is wrapped and the call goes on, with one
    WARNING; strict mode, whose guarantee would be void, raises."""
    from flydsl.compiler import jit_function

    monkeypatch.delattr(jit_function.JitFunction, "_trace")
    compile_ = inspect.getattr_static(jit_function.MlirCompiler, "compile")
    wrapped = _declare(_plain)
    x = torch.empty(4, 64)
    cw.reconfigure()
    try:
        assert wrapped(x, torch.empty(8, 8), torch.empty(4, 4)) is x
        assert wrapped(x, torch.empty(8, 8), torch.empty(4, 4)) is x
        assert inspect.getattr_static(jit_function.MlirCompiler, "compile") is compile_
        [warning] = _warnings(logged)
        assert "cannot be watched" in warning and "JitFunction._trace" in warning
        monkeypatch.setenv(cw.STRICT_ENV, "1")
        cw.reconfigure()
        for _ in range(2):
            with pytest.raises(cw.FlyDSLNotWatched, match="JitFunction._trace"):
                wrapped(x, torch.empty(8, 8), torch.empty(4, 4))
    finally:
        cw.reconfigure()


def test_a_jit_trace_inside_an_entry_call_asks_for_its_warm_up(
    entry, monkeypatch, unwatched
):
    """A kernel that goes through no AOT cache is traced at its first
    launch: the trace asks for the warm-up (whose replay compiled it), and
    strict mode refuses it after that."""
    from flydsl.compiler import jit_function

    traced = []
    monkeypatch.setattr(
        jit_function.JitFunction, "_trace", lambda self, *a, **k: traced.append(self)
    )
    assert cw.watch_flydsl() is None
    kernel = SimpleNamespace(func=_plain)
    trace = jit_function.JitFunction._trace
    trace(kernel)  # outside any entry call
    assert traced == [kernel] and not entry
    wrapped = _declare(lambda x, w, ids: trace(kernel))
    x, ids = torch.empty(4, 64), torch.empty(4, 4, dtype=torch.int32)
    wrapped(x, torch.empty(8, 8), ids)
    assert len(traced) == 2 and len(entry) == 1
    monkeypatch.setenv(cw.STRICT_ENV, "1")
    with pytest.raises(cw.StrictCompileError, match="JIT trace of _plain"):
        wrapped(x, torch.empty(8, 8), ids)
    assert len(traced) == 2

    # A trace that builds nothing (the AOT cache's verify mode traces an
    # entry it found) is no launch's: not refused, no warm-up asked.
    def verifying(x, w, ids):
        with cw.not_a_launch():
            return trace(kernel)

    before = len(entry)
    _declare(verifying)(x, torch.empty(8, 8), ids)
    assert len(traced) == 3 and len(entry) == before


# --- The warm-up of signatures -----------------------------------------------


@pytest.fixture
def replay_env(tmp_path, monkeypatch, entry):
    """The warm-up of signatures on gfx950 / 256 CUs, its replay process
    stood in for: it answers each signature in the results file, with the
    dependencies ``state.deps`` (a tuned table, a variable, a source)."""
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    table = tmp_path / "tuned.csv"
    table.write_text("a,b\n1,2\n")
    state = SimpleNamespace(
        commands=[],
        returncode=0,
        fail=(),
        delay=0.0,
        running=0,
        most=0,
        table=table,
        tables=[],  # more tables a replay reads: (config, path) callables
    )
    guard = threading.Lock()

    def deps():
        return {
            "sources": {"ops/flydsl/call_warm_up.py": state.source_digest},
            "env": {
                "GPTOSS_SWIGLU_MXFP4_BF16_BOUND": os.environ.get(
                    "GPTOSS_SWIGLU_MXFP4_BF16_BOUND"
                )
            },
            "tables": [
                {"path": str(table), "sha": aot_warm_up._file_digest(str(table))},
                *aot_warm_up.replay_deps([], dict(read() for read in state.tables))[
                    "tables"
                ],
            ],
        }

    def run_process(command, env, log, timeout):
        specs = command[command.index("--spec") + 1 :]
        with guard:
            state.commands.append((command, env, specs))
            state.running += 1
            state.most = max(state.most, state.running)
        time.sleep(state.delay)
        answers = {
            spec: {
                "code": 1 if any(f in spec for f in state.fail) else state.returncode,
                "deps": deps(),
                "seconds": 0.1,
            }
            for spec in specs
        }
        results = command[command.index("--results") + 1]
        pathlib.Path(results).write_text(json.dumps(answers))
        with guard:
            state.running -= 1
        return max(a["code"] for a in answers.values())

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    for name in (
        aot_env.RUNTIME_BUILD,
        "COMPILE_ONLY",
        aot_env.REPLAY,
        "AITER_FLYDSL_AOT_CACHE",
        "GPTOSS_SWIGLU_MXFP4_BF16_BOUND",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up, "_run_process", run_process)
    monkeypatch.setattr(aot_warm_up, "_source_digest", lambda path: state.source_digest)
    state.source_digest = "as-imported"
    monkeypatch.setattr(cw, "warm_up_signatures", _REAL_WARM_UP_SIGNATURES)

    def new_process():
        monkeypatch.setattr(cw, "_settled", {})
        monkeypatch.setattr(cw, "_replayed", [])

    state.new_process = new_process
    return state


_REAL_WARM_UP_SIGNATURES = cw.warm_up_signatures


def test_a_signature_is_replayed_once_and_stamped(replay_env):
    from aiter.ops.flydsl import aot_warm_up

    signature = _sig(**_call(4, limit=7.0))
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert cw.warm_up_call(_sig(**_call(64, limit=7.0))) == aot_warm_up.WARMED_UP
    [(command, env, [spec])] = replay_env.commands
    assert cw.REPLAY_MODULE in command and env[aot_env.REPLAY] == "1"
    written = cs.CallSignature.from_json(json.loads(pathlib.Path(spec).read_text()))
    assert written == signature
    assert command[command.index("--arch") + 1] == "gfx950"
    named = pathlib.Path(spec).with_suffix(".done")
    assert f"call-{_TEST_ENTRY}-{signature.digest()}" == named.stem
    [stamp] = aot_warm_up.dep_stamps(named)
    assert set(json.loads(stamp.read_text())["deps"]) == {"sources", "env", "tables"}
    assert not list(stamp.parent.glob("*.results*")) + list(stamp.parent.glob("*.tmp*"))
    # Another process finds the stamp; another signature is replayed.
    replay_env.new_process()
    assert cw.warm_up_call(signature) == aot_warm_up.ALREADY_WARMED_UP
    assert cw.warm_up_call(_sig(**_call(4, limit=8.0))) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 2


def test_a_stamp_holds_while_what_its_replay_depended_on_does(
    replay_env, monkeypatch, logged
):
    """What a replay read is recorded in its stamp, not listed by hand: a
    tuned table it read, a variable its sources name, a source it imported.
    Any of them changed, and the stamp is stale."""
    from aiter.ops.flydsl import aot_warm_up

    signature = _sig(**_call(4, limit=7.0))

    def again():
        replay_env.new_process()
        return cw.warm_up_call(signature)

    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert again() == aot_warm_up.ALREADY_WARMED_UP
    replay_env.table.write_text("a,b\n1,3\n")
    assert again() == aot_warm_up.WARMED_UP
    assert any("tuned.csv changed" in r.getMessage() for r in logged)
    stamps = lambda: aot_warm_up.dep_stamps(cw._stamp_of(signature, "gfx950", 256))
    assert len(stamps()) == 1  # the stale one is gone
    # Another value of a variable is another environment (a rank's, a
    # second deployment's): replayed once, and its stamp stays beside the
    # first one's, so that neither is replayed again.
    monkeypatch.setenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", "16")
    assert again() == aot_warm_up.WARMED_UP
    assert again() == aot_warm_up.ALREADY_WARMED_UP
    assert len(stamps()) == 2
    # Within a process a settled warm-up holds under the variables it ran
    # under.
    assert cw._known(signature) is not None
    monkeypatch.delenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND")
    assert cw._known(signature) is None
    assert cw.warm_up_call(signature) == aot_warm_up.ALREADY_WARMED_UP
    assert again() == aot_warm_up.ALREADY_WARMED_UP
    assert len(replay_env.commands) == 3
    # A source that changed (an update of aiter) leaves no stamp valid; the
    # old ones are another aiter's, which may still use the directory.
    replay_env.source_digest = "edited"
    assert again() == aot_warm_up.WARMED_UP
    assert again() == aot_warm_up.ALREADY_WARMED_UP
    assert len(replay_env.commands) == 4 and len(stamps()) == 3
    replay_env.source_digest = "as-imported"
    assert again() == aot_warm_up.ALREADY_WARMED_UP
    # They do not pile up without end.
    for n in range(aot_warm_up._MAX_DEP_STAMPS + 3):
        replay_env.source_digest = f"edit {n}"
        assert again() == aot_warm_up.WARMED_UP
    assert len(stamps()) == aot_warm_up._MAX_DEP_STAMPS


def test_another_environment_s_table_and_failure_are_left_to_it(
    replay_env, monkeypatch, tmp_path
):
    """A tuned table a variable names (``AITER_CONFIG_*``, which is no
    variable of a stamp's ``env``) that another process points elsewhere
    is another environment's, not a table that changed: each keeps its own
    stamp. A replay that failed under another environment's variables does
    not hold this one's back."""
    from aiter.ops.flydsl import aot_warm_up

    name = "AITER_CONFIG_TEST_FMOE"
    tables = {None: tmp_path / "a.csv", "b": tmp_path / "b.csv"}
    tables[None].write_text("token\n1\n")
    tables["b"].write_text("token\n2\n")
    config = (name, str(tables[None]), "tuned_test_fmoe")

    def config_file(config, set_to):
        return str(tables[set_to])

    monkeypatch.setattr(aot_warm_up, "_config_file", config_file)
    replay_env.tables.append(
        lambda: (config, config_file(config, os.environ.get(name)))
    )
    signature = _sig(**_call(4, limit=7.0))

    def warm(set_to, signature=signature):
        replay_env.new_process()
        if set_to is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, set_to)
        return cw.warm_up_call(signature)

    assert warm(None) == aot_warm_up.WARMED_UP
    assert warm("b") == aot_warm_up.WARMED_UP
    assert warm(None) == aot_warm_up.ALREADY_WARMED_UP
    assert warm("b") == aot_warm_up.ALREADY_WARMED_UP
    assert len(replay_env.commands) == 2
    # The table itself changed: stale, as before.
    tables[None].write_text("token\n3\n")
    assert warm(None) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 3
    # A failure under another value of a variable the sources name.
    other = _sig(**_call(4, limit=3.0))
    monkeypatch.setenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", "16")
    replay_env.returncode = 1
    assert warm(None, other) == aot_warm_up.FAILED
    replay_env.returncode = 0
    assert warm(None, other) == aot_warm_up.FAILED  # its own: not at once
    monkeypatch.delenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND")
    assert warm(None, other) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 5
    # Two environments that both fail: another environment's failure is run
    # again only while the tries of the file last, not at every start.
    third = _sig(**_call(4, limit=5.0))
    replay_env.returncode = 1
    ran = []
    for bound in ("16", None, "16", None, "16"):
        if bound is None:
            monkeypatch.delenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", raising=False)
        else:
            monkeypatch.setenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", bound)
        before = len(replay_env.commands)
        assert warm(None, third) == aot_warm_up.FAILED
        ran.append(len(replay_env.commands) - before)
    replay_env.returncode = 0
    monkeypatch.delenv("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", raising=False)
    assert ran == [1, 1, 1, 0, 0]


def test_what_a_replay_depended_on_is_what_it_imported_and_read(monkeypatch, tmp_path):
    """The dependencies of a replay: the aiter sources imported, the
    variables those name (not a rank's own, a device's, a path), the tuned
    tables asked of ``AITER_CONFIGS`` while it recorded."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops.flydsl import aot_warm_up

    sources = aot_warm_up.imported_sources()
    assert {"ops/flydsl/call_warm_up.py", "ops/flydsl/aot_warm_up.py"} <= set(sources)
    assert all(not os.path.isabs(s) and s.endswith(".py") for s in sources)
    monkeypatch.setattr(AITER_CONFIGS, "reads", {})
    path = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
    reads = dict(AITER_CONFIGS.reads)
    monkeypatch.setattr(AITER_CONFIGS, "reads", None)
    [(config, read)] = reads.items()
    assert read == path and config[0] == "AITER_CONFIG_GEMM_BF16"
    named = tmp_path / "meta.json"
    named.write_text("{}")
    pytest.importorskip("aiter.fused_moe")
    deps = aot_warm_up.replay_deps(aot_warm_up.imported_sources(), reads, [str(named)])
    assert deps["sources"]["ops/flydsl/call_warm_up.py"] == aot_warm_up._source_digest(
        str(_REPO_ROOT / "aiter/ops/flydsl/call_warm_up.py")
    )
    assert "GPTOSS_SWIGLU_MXFP4_BF16_BOUND" in deps["env"]
    for name in (
        "HIP_VISIBLE_DEVICES",
        "COMPILE_ONLY",
        "PATH",
        "LOCAL_RANK",
        "RANK",
        aot_env.STRICT,
        aot_env.WARM_UP,
        # What a replay does not inherit is no part of what it ran under.
        *aot_env.TUNING_SWITCHES,
    ):
        assert name not in deps["env"], name
    from aiter.aot.flydsl.common import replay_env as env_of

    monkeypatch.setenv("AITER_TUNE_GEMM", "1")
    assert not set(aot_env.TUNING_SWITCHES) & set(env_of("gfx950"))
    assert [t.get("config", t.get("path")) for t in deps["tables"]] == [
        list(config),
        str(named),
    ]
    assert aot_warm_up.deps_changed(deps) is None
    named.write_text("{ }")
    kind, what = aot_warm_up.deps_changed(deps)
    assert kind == "tables" and "meta.json changed" in what
    # The lookup keeps the cache_clear its callers use.
    AITER_CONFIGS.get_config_file.cache_clear()


def test_a_failed_replay_is_not_stamped_and_not_run_again_at_once(replay_env):
    from aiter.ops.flydsl import aot_warm_up

    replay_env.returncode = 1
    signature = _sig(**_call(4))
    assert cw.warm_up_call(signature) == aot_warm_up.FAILED
    replay_env.new_process()
    replay_env.returncode = 0
    assert cw.warm_up_call(signature) == aot_warm_up.FAILED
    assert len(replay_env.commands) == 1
    # A failure is one of the sources and tables its replay ran on: once
    # one of them changed (a fix), the replay is run again.
    replay_env.new_process()
    replay_env.table.write_text("a,b\n1,9\n")
    assert cw.warm_up_call(signature) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 2
    # A failure file of any other content is a failure all the same.
    other = _sig(**_call(4, limit=3.0))
    stamp, _, _ = cw._pending(other)
    for content in ("1 old format\n", "1 reason\n[1, 2]\n", "1 reason\nnull\n"):
        stamp.with_suffix(".failed").write_text(content)
        assert cw._pending(other)[0] == aot_warm_up.FAILED, content


def test_strict_mode_raises_at_a_build_after_a_warm_up_that_failed(entry, monkeypatch):
    """Strict mode holds a call to "nothing is built at a launch": a replay
    that failed leaves the call's kernels to its launches, which is what
    strict mode is there to find. A call whose warm-up is off or skipped is
    held to nothing."""
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(cw.STRICT_ENV, "1")
    args = (torch.empty(4, 64), torch.empty(8, 8), torch.empty(4, 4))
    call = _declare(lambda x, w, ids: cw.check_launch("kernel_a", "AOT cache miss of"))
    entry.outcome = aot_warm_up.FAILED
    with pytest.raises(cw.StrictCompileError, match="warm-up failed"):
        call(*args)
    assert cw.violations() == [("kernel_a", None)]
    for outcome in (aot_warm_up.SKIPPED, aot_warm_up.NO_JOB):
        entry.outcome = outcome
        call(*args)
    assert len(cw.violations()) == 1
    # An instance whose replay failed: its methods' launches too.
    cw.ENTRIES.pop("test_failed_instance", None)

    @cw.replayed_instance("test_failed_instance")
    class Model:
        def __init__(self, *, width):
            pass

        def forward(self):
            cw.check_launch("kernel_b", "AOT cache miss of")

    entry.outcome = aot_warm_up.FAILED
    model = Model(width=4)
    with pytest.raises(cw.StrictCompileError, match="warm-up failed"):
        model.forward()
    entry.outcome = aot_warm_up.SKIPPED
    Model(width=8).forward()


def test_a_caller_with_a_signature_at_every_call_is_not_replayed_without_end(
    entry, monkeypatch, logged
):
    """A parameter that follows the token count without being declared a
    token parameter makes a signature of every call: after some, the
    process stops replaying that entry and says which call."""
    monkeypatch.setattr(cw, "_MAX_SIGNATURES", 3)
    monkeypatch.setattr(cw, "_signatures_of_entry", {})
    monkeypatch.setattr(cw, "_reported_unreplayable", set())
    call = _declare(lambda x, w, ids, parts=None: cw.warm_up_launch())
    w = torch.empty(8, 8)

    def at(m):  # ``parts`` holds a per-token tensor the entry cannot blank
        return call(torch.empty(m, 8), w, torch.empty(m, 2), parts=[torch.empty(m)])

    assert [at(m) is not None for m in (1, 2, 3, 4, 5, 2)] == [
        True,
        True,
        True,
        False,
        False,
        True,
    ]
    assert len(entry) == 4
    [warning] = _warnings(logged)
    assert "3 call signatures" in warning and "parts=" in warning


def test_no_device_is_a_quiet_skip(replay_env, monkeypatch, logged):
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    def no_device():
        raise RuntimeError("Unable to detect a ROCm GPU architecture")

    monkeypatch.setattr(aot_cache, "_target_arch", no_device)
    assert cw.warm_up_call(_sig(**_call(4))) == aot_warm_up.SKIPPED
    assert not replay_env.commands and not logged


@pytest.mark.parametrize("name", [aot_env.WARM_UP, aot_env.WARM_UP_SHAPES])
def test_the_warm_up_switches_turn_a_call_s_warm_up_off(replay_env, monkeypatch, name):
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(name, "off")
    assert cw.warm_up_call(_sig(**_call(4))) == aot_warm_up.OFF
    assert not replay_env.commands


def test_a_call_a_settled_replay_made_is_not_replayed_again(replay_env):
    """Two signatures of one caller differ where a single call leaves open
    what follows M: the replay of the first made the second call too. A
    call of more tokens than the bound is replayed at its own token count."""
    from aiter.ops.flydsl import aot_warm_up

    # A scale of as many rows as there are experts, at M = that many.
    fixed = _sig(**_call(4, scale=torch.empty(8, 1)))
    assert cw.warm_up_call(fixed) == aot_warm_up.WARMED_UP
    at_eight = _sig(**_call(8, scale=torch.empty(8, 1)))
    assert at_eight.key() != fixed.key() and cs.covers(fixed, at_eight)
    assert cw.warm_up_call(at_eight) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 1
    # A scale of M rows is another caller's.
    per_token = _sig(**_call(4, scale=torch.empty(4, 1)))
    assert not cs.covers(fixed, per_token)
    assert cw.warm_up_call(per_token) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 2
    # One token: whatever layout the tensors of M rows have.
    assert cs.covers(fixed, _sig(**_call(1, scale=torch.empty(8, 1))))
    # Past the bound: its own signature, replayed at that token count.
    small, big = _sig(max_m=64, **_call(8)), _sig(max_m=64, **_call(100))
    assert cw.warm_up_call(small) == aot_warm_up.WARMED_UP
    assert not cs.covers(small, big) and big.key() != small.key()
    assert cw.warm_up_call(big) == aot_warm_up.WARMED_UP
    assert cw.warm_up_call(_sig(max_m=64, **_call(100))) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 4
    assert cw.warm_up_call(_sig(max_m=64, **_call(101))) == aot_warm_up.WARMED_UP
    assert len(replay_env.commands) == 5


def test_signatures_are_replayed_together_by_one_process(replay_env):
    """A batch (a server's warm-up before it serves) is one replay process
    for every signature without a stamp; each is stamped by its own answer,
    also where the process failed at another."""
    from aiter.ops.flydsl import aot_warm_up

    signatures = [_sig(**_call(4, limit=float(n))) for n in range(5)]
    assert cw.warm_up_call(signatures[0]) == aot_warm_up.WARMED_UP
    replay_env.fail = (signatures[3].digest(),)
    outcomes = cw.warm_up_signatures(signatures + signatures[:2])
    assert outcomes == [
        aot_warm_up.WARMED_UP,
        aot_warm_up.WARMED_UP,
        aot_warm_up.WARMED_UP,
        aot_warm_up.FAILED,
        aot_warm_up.WARMED_UP,
        aot_warm_up.WARMED_UP,
        aot_warm_up.WARMED_UP,
    ]
    assert [len(specs) for _, _, specs in replay_env.commands] == [1, 4]
    replay_env.new_process()
    again = cw.warm_up_signatures(signatures)
    assert again.count(aot_warm_up.ALREADY_WARMED_UP) == 4
    assert again[3] == aot_warm_up.FAILED and len(replay_env.commands) == 2
    # A process that ends without an answer for a signature failed at it.
    replay_env.new_process()
    replay_env.fail = ()
    more = [_sig(**_call(4, limit=float(n))) for n in (10, 11)]

    def crashed(command, env, log, timeout):
        specs = command[command.index("--spec") + 1 :]
        results = command[command.index("--results") + 1]
        pathlib.Path(results).write_text(
            json.dumps({specs[0]: {"code": 0, "deps": {}}})
        )
        return -9

    import aiter.ops.flydsl.aot_warm_up as module

    original, module._run_process = module._run_process, crashed
    try:
        assert sorted(cw.warm_up_signatures(more)) == sorted(
            [aot_warm_up.WARMED_UP, aot_warm_up.FAILED]
        )
    finally:
        module._run_process = original


def test_only_calls_of_one_signature_wait_for_each_other(replay_env):
    """Threads (and ranks) whose calls have different signatures replay
    side by side; those with the same signature share one replay."""
    from aiter.ops.flydsl import aot_warm_up

    replay_env.delay = 0.5
    outcomes = []

    def warm_up(limit):
        outcomes.append(cw.warm_up_call(_sig(**_call(4, limit=limit))))

    threads = [threading.Thread(target=warm_up, args=(float(n % 3),)) for n in range(6)]
    started = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes == [aot_warm_up.WARMED_UP] * 6
    assert len(replay_env.commands) == 3 and replay_env.most == 3
    assert time.time() - started < 1.4  # not one after the other


def test_a_replay_another_process_runs_is_waited_for_not_run_twice(
    replay_env, monkeypatch
):
    """The lock is one replay's (its stamp's): a process that finds it held
    waits for that replay and takes its stamp; replays of other stamps are
    not waited for."""
    import fcntl

    from aiter.ops.flydsl import aot_warm_up

    signature, other = _sig(**_call(4, limit=1.0)), _sig(**_call(4, limit=2.0))
    assert cw.warm_up_call(other) == aot_warm_up.WARMED_UP
    replay_env.new_process()
    stamp, arch, cu = cw._pending(signature)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    with open(stamp.with_suffix(".lock"), "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # another process, replaying it
        with aot_warm_up.stamp_lock(stamp, wait=False) as locked:
            assert not locked
        done = []
        thread = threading.Thread(
            target=lambda: done.append(cw.warm_up_call(signature))
        )
        thread.start()
        # Another signature is not held up by it.
        assert cw.warm_up_call(_sig(**_call(4, limit=3.0))) == aot_warm_up.WARMED_UP
        assert cw.warm_up_call(other) == aot_warm_up.ALREADY_WARMED_UP
        time.sleep(0.5)
        assert not done
        # The other process stamps it and lets go.
        aot_warm_up.stamp_replay(stamp, "x", 0, 1.0, ["replay"], stamp, deps={})
        assert not stamp.exists() and len(aot_warm_up.dep_stamps(stamp)) == 1
        fcntl.flock(held, fcntl.LOCK_UN)
        thread.join(10)
    assert done == [aot_warm_up.ALREADY_WARMED_UP]
    assert len(replay_env.commands) == 2  # ``other`` and limit=3.0
    assert aot_warm_up._replay_slots() >= 1
    monkeypatch.setenv(aot_env.WARM_UP_JOBS, "100000")
    assert aot_warm_up._replay_slots() == 1


# --- Warming up before serving -------------------------------------------------


def test_a_server_warms_its_calls_up_before_it_serves(replay_env, monkeypatch):
    """``warm_up_calls`` takes the calls as a server makes them: a public
    function is run as far as its first entry and no further (nothing
    launches), and the signatures replay in one process."""
    from aiter.ops.flydsl import aot_warm_up

    reached = []

    def body(x, w, ids, mode="a"):
        reached.append("the entry's body")
        return x

    inner = _declare(body)

    def public(x, w, ids, mode="a"):  # routing above the entry
        try:
            return inner(x.contiguous(), w, ids, mode=mode)
        except Exception:  # noqa: BLE001  a caller that catches everything
            reached.append("caught")
            raise

    w = torch.empty(8, 8)
    calls = [
        (public, (torch.empty(1, 8), w, torch.empty(1, 2))),
        (public, (torch.empty(1, 8), w, torch.empty(1, 2)), {"mode": "b"}),
        (inner, (torch.empty(5, 8), w, torch.empty(5, 2))),
        (lambda: "reaches no entry", ()),
    ]
    outcomes = cw.warm_up_calls(calls)
    assert not reached and cw._local.collecting is None and cw._FAST
    assert [o for _, o in outcomes] == [aot_warm_up.WARMED_UP] * 3
    assert outcomes[0][0].key() == outcomes[2][0].key()  # the same but M
    assert [len(specs) for _, _, specs in replay_env.commands] == [2]
    assert cw.warm_up(public, torch.empty(9, 8), w, torch.empty(9, 2)) == (
        aot_warm_up.WARMED_UP
    )
    assert cw.warm_up(lambda: None) is None
    assert len(replay_env.commands) == 1
    # A call made after it is warmed up already: its launches wait for none.
    held = _declare(lambda x, w, ids, mode="a": cw.warm_up_launch())(
        torch.empty(3, 8), w, torch.empty(3, 2)
    )
    assert held is not None and len(replay_env.commands) == 1
    # Switched off, the calls are named and nothing replays.
    replay_env.new_process()
    monkeypatch.setenv(aot_env.WARM_UP_SHAPES, "0")
    assert [o for _, o in cw.warm_up_calls(calls[1:2])] == [aot_warm_up.OFF]
    monkeypatch.delenv(aot_env.WARM_UP_SHAPES)
    # A later process warms up what the directory's earlier ones replayed,
    # e.g. after an update that left their stamps stale.
    replay_env.source_digest = "edited"
    recorded = cw.warm_up_recorded()
    assert len(recorded) == 2 and {o for _, o in recorded} == {aot_warm_up.WARMED_UP}
    assert [len(specs) for _, _, specs in replay_env.commands] == [2, 2]
    assert {o for _, o in cw.warm_up_recorded()} == {aot_warm_up.WARMED_UP}
    replay_env.new_process()
    assert {o for _, o in cw.warm_up_recorded()} == {aot_warm_up.ALREADY_WARMED_UP}
    assert len(replay_env.commands) == 2


# --- The AOT cache -------------------------------------------------------------


def test_an_aot_cache_miss_warms_the_call_up_outside_the_cache_s_lock(
    entry, monkeypatch, tmp_path
):
    """A launch that finds no entry on disk asks for the warm-up of the
    entry call it is part of before it takes the cache's lock, then looks
    again; what is still missing is built at the launch, or refused by
    strict mode before it builds."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl import aot_cache

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    cache = aot_cache.FlyDSLAotCache("test_call_warm_up_strict", sources=())
    events = []

    class Built(Exception):
        pass

    def launch_build(*a):
        events.append("build")
        raise Built

    def find(out_dir, digest, args):
        events.append("find")
        return None

    def warm_up_signatures(signatures):
        # Free while a replay runs: the cache's other keys launch meanwhile.
        free = cache._lock.acquire(blocking=False)
        if free:
            cache._lock.release()
        events.append(f"warm-up M={signatures[0].m} lock {'free' if free else 'HELD'}")
        return ["warmed up"]

    monkeypatch.setattr(cache, "_launch_build", launch_build)
    monkeypatch.setattr(cache, "_find", find)
    monkeypatch.setattr(cw, "warm_up_signatures", warm_up_signatures)

    @flyc.jit
    def launch(n: fx.Constexpr[int]):
        pass

    def miss():
        with pytest.raises(Built):
            cache.launch(("k", 1), lambda: launch, 1)

    # Outside an entry call: built at the launch, as ever.
    miss()
    assert events == ["find", "find", "build"]
    # Inside one: its warm-up first, another look, then the build; a second
    # miss of the same call asks for no second warm-up.
    del events[:]

    def body(x, w, ids):
        miss()
        miss()

    _declare(body)(torch.empty(6, 64), torch.empty(8, 8), torch.empty(6, 4))
    assert events == [
        "find",
        "warm-up M=6 lock free",
        "find",
        "build",
        "find",
        "find",
        "build",
    ]
    # Strict mode: refused before it builds.
    del events[:]
    monkeypatch.setenv(cw.STRICT_ENV, "1")

    def strict_body(x, w, ids):
        with pytest.raises(cw.StrictCompileError):
            cache.launch(("k", 1), lambda: launch, 1)

    _declare(strict_body)(torch.empty(6, 64), torch.empty(8, 8), torch.empty(6, 4))
    assert events == ["find", "warm-up M=6 lock free", "find"]
    # preload takes the same way.
    del events[:]

    def preloading(x, w, ids):
        with pytest.raises(cw.StrictCompileError):
            cache.preload(("k", 1), lambda: launch, 1)

    _declare(preloading)(torch.empty(6, 64), torch.empty(8, 8), torch.empty(6, 4))
    assert events == ["find", "warm-up M=6 lock free", "find"]


# --- The switches ----------------------------------------------------------------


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
        assert aot_env.env_flag("X_SWITCH", not on) is on
        assert common.prebuild_asked("X_SWITCH") is on
    # Anything else is the default, whichever that is: "1.0" is no "on".
    for value in ("maybe", "1.0", "2", ""):
        monkeypatch.setenv("X_SWITCH", value)
        assert aot_env.env_flag("X_SWITCH", True) and not aot_env.env_flag(
            "X_SWITCH", False
        )
        assert not common.prebuild_asked("X_SWITCH")
    monkeypatch.setenv("X_NUMBER", "nonsense")
    assert (
        aot_env.env_int("X_NUMBER", 7) == 7
        and aot_env.env_number("X_NUMBER", 2.5) == 2.5
    )
    monkeypatch.setenv("X_NUMBER", "-3")
    assert aot_env.env_int("X_NUMBER", 7, minimum=1) == 7
    for name in (aot_env.RUNTIME_BUILD, "COMPILE_ONLY", aot_env.REPLAY):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(aot_warm_up.ENV, "false")
    assert not aot_warm_up.enabled()
    monkeypatch.setenv(aot_warm_up.ENV, "on")
    assert aot_warm_up.enabled()
    monkeypatch.setenv(aot_env.RUNTIME_BUILD, "No")
    assert not aot_warm_up.enabled()
    # The token bound follows the runtime's last tier of padded M.
    from aiter.moev2.shapes import _PADDED_M_TIERS

    monkeypatch.delenv(aot_env.WARM_UP_MAX_M, raising=False)
    assert cw.max_m() == 8 * max(_PADDED_M_TIERS)
    monkeypatch.setenv(aot_env.WARM_UP_MAX_M, "64")
    assert cw.max_m() == 64


def test_every_variable_of_the_warm_up_is_listed_once_and_documented():
    """One list (``aiter/aot/flydsl/env.py``): the warm-up's sources name
    no variable of its own that is not in it, and the design doc lists each."""
    doc = (_REPO_ROOT / "docs/flydsl_aot_cache.md").read_text()
    for name in aot_env.WARM_UP_ENV:
        assert f"`{name}" in doc, name
    named = set()
    for path in (
        "aiter/ops/flydsl/call_warm_up.py",
        "aiter/ops/flydsl/call_signature.py",
        "aiter/ops/flydsl/aot_warm_up.py",
        "aiter/aot/flydsl/call_replay.py",
        "aiter/aot/flydsl/env.py",
    ):
        source = (_REPO_ROOT / path).read_text()
        named |= set(re.findall(r"AITER_FLYDSL_AOT_[A-Z_]*[A-Z]", source))
    known = {*aot_env.WARM_UP_ENV, *aot_env.REPLAY_ENV}
    known |= {"AITER_FLYDSL_AOT_CACHE", "AITER_FLYDSL_AOT_CACHE_DIR"}
    assert named <= known, named - known


# --- The replay ------------------------------------------------------------------


def test_what_a_call_raises_at_a_token_count_says_of_it_by_its_type():
    """The runtime's own refusal and another backend's launch are errors of
    their own types; anything else fails the replay, whatever its type and
    wherever it was raised."""
    from aiter.aot.flydsl import call_replay
    from aiter.aot.flydsl.dry_run import GpuRuntimeReached, OtherBackend
    from aiter.utility import unsupported

    verdict = call_replay._verdict
    for error in (
        unsupported.UnsupportedValue("M overflows"),
        unsupported.UnsupportedRuntime("M exceeds"),
        unsupported.UnsupportedOperation("no kernel"),
        unsupported.UnsupportedAssertion(),
    ):
        assert verdict(error) == call_replay._REFUSED
        assert isinstance(error, unsupported.Unsupported)
    # Each is still the built-in error such a refusal was.
    assert issubclass(unsupported.UnsupportedValue, ValueError)
    assert issubclass(unsupported.UnsupportedRuntime, RuntimeError)
    assert issubclass(unsupported.UnsupportedOperation, NotImplementedError)
    assert verdict(OtherBackend("Triton launch")) == call_replay._OTHER_BACKEND
    for error in (
        ValueError("no"),
        NotImplementedError("aten::op on the Meta backend"),
        RuntimeError("cannot reshape tensor of 0 elements"),
        AssertionError(),
        KeyError("row"),
        TypeError("stand-in"),
        AttributeError("x"),
        GpuRuntimeReached("z"),
    ):
        assert verdict(error) == call_replay._FAILED


def test_the_token_counts_a_replay_starts_with():
    from aiter.aot.flydsl import call_replay

    points = call_replay.token_points(3000, 1 << 20)
    assert set(range(17)) <= set(points) and 3000 in points
    for power in (32, 1024, 131072, 1 << 20):
        assert {power - 1, power, power + 1} & set(points) == (
            {power - 1, power, power + 1} if power < (1 << 20) else {power - 1, power}
        )
    assert {32767, 32768, 131071, 131072, 262144, 524288} <= set(points)
    assert max(points) == 1 << 20
    assert max(call_replay.token_points(5_000_000, 1024)) == 5_000_000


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
    points = call_replay.token_points(None, 4096, tables=(str(table), str(moe)))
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
    tiled = call_replay.token_points(None, 1 << 20, tiles=True)
    assert {1599, 1600, 1601, 16367, 16368, 16369, 16640, 16641, 130816, 131072} <= set(
        tiled
    )
    assert 16400 not in tiled and 131328 not in tiled and max(tiled) <= 1 << 20


def test_a_device_probe_is_answered_both_ways(monkeypatch):
    """A host query that asks which kernels the live device has cannot be
    answered in a replay (the device is hidden): the call is replayed under
    either answer, and refused only where it is under both."""
    from aiter.aot.flydsl import call_replay
    from aiter.utility.unsupported import UnsupportedValue

    seen = []

    def run(signature, m):
        answer = None
        if m != "no probe":
            call_replay._Probes.asked = True
            answer = call_replay._Probes.answer
        seen.append(answer)
        if m == "refused under 1" and answer == 1 or m == "refused":
            raise UnsupportedValue("no kernel")
        if m == "fails under 0" and answer == 0:
            raise ValueError("the dry run's own")

    monkeypatch.setattr(call_replay, "_run", run)
    call_replay._run_each_answer(None, "no probe")
    assert seen == [None]
    del seen[:]
    call_replay._run_each_answer(None, "probe")
    assert seen == [1, 0]
    call_replay._run_each_answer(None, "refused under 1")
    with pytest.raises(UnsupportedValue):
        call_replay._run_each_answer(None, "refused")
    # A failure under either answer is the replay's.
    with pytest.raises(ValueError, match="own"):
        call_replay._run_each_answer(None, "fails under 0")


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
    assert json.loads(out.read_text())["compile_time"] is None
    monkeypatch.delenv(aot_cache.ENTRIES_ONLY_ENV)
    common._run_one_to_file(worker, {"kernel_name": "k"}, str(out))
    assert json.loads(out.read_text())["compile_time"] == 1.0
    aot_cache.take_export_failures()


# --- Regressions, compile-only on gfx950 ----------------------------------

_CASES = pathlib.Path(__file__).with_name("flydsl_call_warm_up_cases.py")


_GLUON_MISMATCH = "AMDWMMALayout.__init__() got an unexpected keyword argument"


def test_signatures_of_one_table_replayed_together_each_hold_the_table(tmp_path):
    """A real replay process for two signatures that read the same tuned
    table (a server's ``warm_up_calls``): the table's lookups keep what
    they loaded for the process, and the second signature still holds the
    table in its stamp, starts from its tuned token counts, and builds what
    it builds replayed alone."""
    pytest.importorskip("aiter.fused_moe")
    env = _replay_process(tmp_path)
    env["AITER_FLYDSL_AOT_WARM_UP_MAX_M"] = "4096"
    specs = []
    for case, m0 in (("gemm_a16w16_3d_1000_3000", 5), ("gemm_a16w16_384_7168", 8)):
        spec = tmp_path / f"{case}.json"
        code, out = _run(
            [sys.executable, str(_CASES), "capture", case, str(m0), str(spec)],
            env,
            _REPO_ROOT,
        )
        assert code == 0, out[-3000:]
        specs.append(str(spec))

    def replay(cache, *which):
        results = tmp_path / f"{cache}.results"
        each = {**env, "AITER_FLYDSL_AOT_CACHE_DIR": str(tmp_path / cache)}
        command = [sys.executable, "-m", cw.REPLAY_MODULE, "--arch", "gfx950"]
        command += ["--cu-num", "256", "--entries-only", "--results", str(results)]
        code, out = _run([*command, "--spec", *which], each, _REPO_ROOT)
        assert code == 0, out[-4000:]
        answers = json.loads(results.read_text())
        objects = {p.name for p in (tmp_path / cache).rglob("*.o")}
        return [answers[spec]["deps"]["tables"] for spec in which], objects

    (first, second), together = replay("together", *specs)
    (alone,), _ = replay("alone", specs[1])
    assert second and [t["config"] for t in second] == [t["config"] for t in alone]
    assert [t["config"] for t in first] == [t["config"] for t in second]
    _, of_first = replay("first", specs[0])
    _, of_second = replay("second", specs[1])
    assert together == of_first | of_second and len(of_second) > 10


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
        # (7) activations preshuffled in row pairs (an odd M padded by a
        # row), captured at an even M, which does not show the padding.
        ("gemm_abpreshuffle_6144_7168", 512, "gfx1250"),
        # (8) staged calls (fused_moe_prepare_stage2): a top-1 MXFP4 shape
        # whose tuned rows are 1-stage below 128 tokens, where the runtime
        # refuses a staged call; and a caller that takes the config of the
        # repeated input (config_shape=(topk * M, 1)), which follows M.
        ("staged_topk1", 256, "gfx950"),
        ("staged_repeated", 64, "gfx950"),
    ],
)
def test_a_warmed_up_call_builds_nothing_at_any_token_count(tmp_path, case, m0, arch):
    pytest.importorskip("aiter.fused_moe")
    if case.startswith("mega_"):
        pytest.importorskip("aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2")
    env = _replay_process(tmp_path, arch)
    sig = tmp_path / "sig.json"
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
    if code != 0 and _GLUON_MISMATCH in out:
        # At some token count the call goes to a Triton (gluon) kernel of
        # aiter's that the Triton of this environment cannot make: the
        # launch fails there at run time, and so does its replay.
        pytest.skip(f"this environment's Triton: {_GLUON_MISMATCH}")
    assert code == 0, (
        "\n".join(
            line for line in out.splitlines() if "[FAIL]" in line or "[MISSING]" in line
        )[-3000:]
        + out[-3000:]
    )
    report = tmp_path / "check.json"
    code, out = _run(
        [sys.executable, str(_CASES), "check", case, str(report)], env, _REPO_ROOT
    )
    assert code == 0, out[-4000:]
    totals = json.loads(report.read_text())["totals"]
    assert totals["miss"] == 0 and totals["error"] == 0, out[-4000:]
    # (The runtime refuses a staged call of staged_topk1 below 128 tokens.)
    least = 1 if case.startswith("mega_") else 30 if case == "staged_topk1" else 40
    assert totals["hit"] >= least, totals
