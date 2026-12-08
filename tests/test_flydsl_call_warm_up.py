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
import logging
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
            volatile=("handle",),
        ),
    )
    warmed = []
    monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: warmed.append(sig) or "warmed up")
    monkeypatch.setattr(cw, "_ACTIVE", True)
    monkeypatch.setattr(cw, "_device_info", lambda: (("arch", "gfx950"), ("cu_num", 256)))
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
    """No address, no NaN that is unequal to itself, no pointer passed as an
    int (``volatile``): the same call makes the same signature."""
    one = _sig(**_call(4, limit=float("nan"), handle=0x7F0000001000))
    two = _sig(**_call(4, limit=float("nan"), handle=0x7F0000802000))
    assert one.key() == two.key() and hash(one.key()) == hash(two.key())
    assert one.key() != _sig(**_call(4, limit=float("nan"), handle=0)).key()
    assert pickle.loads(pickle.dumps(one)).key() == one.key()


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
        cw.ENTRIES, _TEST_ENTRY,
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
    for outcome, held in ((aot_warm_up.WARMED_UP, True),
                          (aot_warm_up.ALREADY_WARMED_UP, True),
                          (aot_warm_up.SKIPPED, False), (aot_warm_up.FAILED, False),
                          (aot_warm_up.NO_JOB, False)):
        monkeypatch.setattr(cw, "warm_up_call", lambda sig, on=False: outcome)
        signature = cw._enter(_TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], binder, args, {})
        assert (signature is not None) is held, outcome
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP", "0")
    monkeypatch.setattr(cw, "capture", lambda *a: pytest.fail("captured while off"))
    assert cw._enter(_TEST_ENTRY, cw.ENTRIES[_TEST_ENTRY], binder, args, {}) is None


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
    signature = _sig(**_call(7, w=w, x=padded, mode="b", new=_Color.RED, ctx=_Ctx(2, torch.empty(3))))
    call = cw.remake_call(pickle.loads(pickle.dumps(signature)), 33)
    assert call["x"].shape == (33, 64) and call["x"].stride() == (128, 1)
    assert call["ids"].shape == (33, 4) and call["ids"].is_contiguous()
    assert call["w"].shape == w.shape and call["w"].stride() == w.stride()
    assert call["w"].dtype == w.dtype and call["w"].is_shuffled is True
    assert call["mode"] == "b" and call["new"] is _Color.RED
    assert call["ctx"].width == 2 and call["ctx"].table.shape == (3,)
    assert call["mask"] is None and call["handle"] == 0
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

    for value, on in (("1", True), ("true", True), ("Yes", True), ("ON", True),
                      ("0", False), ("false", False), ("no", False), (" Off ", False)):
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
    for name in ("AITER_FLYDSL_AOT_RUNTIME_BUILD", "COMPILE_ONLY", "AITER_AOT_REPLAY",
                 "AITER_FLYDSL_AOT_CACHE", aot_warm_up.ENV, aot_warm_up.SHAPES_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)
    table = tmp_path / "tuned.csv"
    table.write_text("a,b\n1,2\n")
    monkeypatch.setitem(
        cw.ENTRIES, _TEST_ENTRY,
        dataclasses.replace(cw.ENTRIES[_TEST_ENTRY], tables=f"{__name__}:_tables"),
    )
    _TABLES[:] = [str(table)]
    monkeypatch.setattr(cw, "warm_up_call", _REAL_WARM_UP_CALL)
    monkeypatch.setattr(cw, "_settled", {})
    state.table = table
    state.new_process = lambda: monkeypatch.setattr(cw, "_settled", {})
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


@pytest.mark.parametrize("name", ["AITER_FLYDSL_AOT_WARM_UP", "AITER_FLYDSL_AOT_WARM_UP_SHAPES"])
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
        return {"m": m, "entries": [["c", "a" if m < 100 else "b"]], "kernels": []}

    named = {m: result(m) for m in (1, 64, 128, 512, 1024)}
    rounds = 0
    while True:
        middles = [m for m in call_replay._between(named) if m not in named]
        if not middles:
            break
        rounds += 1
        named.update({m: result(m) for m in middles})
    served = sorted(m for m in named if "error" not in named[m])
    assert 99 in named and 100 in named and rounds <= 7
    # Nothing between two M that request the same, nor past a refused one.
    assert not [m for m in named if 128 < m < 512 or 512 < m < 1024]
    assert served[-1] == 512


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
            target = cw.resolve(entry.target)
        except ImportError:  # MegaMoE without mori
            assert entry.kind == "instance", entry.target
            continue
        if entry.kind == "instance":
            target = target.__init__
        assert getattr(target, "__wrapped_entry__", None) == name, entry.target
    for path in ("aiter/fused_moe.py", "aiter/moev2/dispatch/resolver.py",
                 "aiter/ops/flydsl/grouped_moe_gfx1250.py",
                 "aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py"):
        source = (_REPO_ROOT / path).read_text()
        assert "warm_up_tuned_shape" not in source and "warm_up_instance" not in source
    assert not (_REPO_ROOT / "aiter/ops/flydsl/moe_warm_up.py").exists()


# --- Regressions, compile-only on gfx950 ----------------------------------

_CASES = pathlib.Path(__file__).with_name("flydsl_call_warm_up_cases.py")


def _gfx950_replay_process(tmp_path):
    from aiter.aot.flydsl.common import replay_env as env_of

    env = env_of("gfx950", 32)
    env.update(
        PYTHONPATH=os.pathsep.join(p for p in sys.path if isinstance(p, str)),
        AITER_FLYDSL_AOT_CACHE_DIR=str(tmp_path / "aot"),
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "fly"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("AITER_FLYDSL_AOT_WARM_UP", None)
    return env


def _run(command, env, cwd):
    proc = subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "case,m0",
    [
        # (1) MiniMax-M3.1 EP4: a BF16 combine wire, never warmed up before.
        ("mega_m31_bf16", 0),
        # (2) #9360 _unsorted rows: with an expert mask, and M * topk > E.
        ("unsorted_ep", 4),
        ("unsorted", 1),
        # (3) a swiglu_limit with no row of the limit table.
        ("swiglu_limit", 16),
        # (4) test_moe_2stage -q 7 -a Swiglu: fp8 activations, bias, pads.
        ("q7_swiglu", 64),
    ],
)
def test_a_warmed_up_call_builds_nothing_at_any_token_count(tmp_path, case, m0):
    pytest.importorskip("aiter.fused_moe")
    if case.startswith("mega_"):
        pytest.importorskip("aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2")
    env = _gfx950_replay_process(tmp_path)
    sig = tmp_path / "sig.pkl"
    code, out = _run([sys.executable, str(_CASES), "capture", case, str(m0), str(sig)], env, _REPO_ROOT)
    assert code == 0, out[-4000:]
    code, out = _run(
        [sys.executable, "-m", cw.REPLAY_MODULE, "--arch", "gfx950", "--cu-num", "256",
         "--entries-only", "--spec", str(sig)],
        env, _REPO_ROOT,
    )
    assert code == 0, out[-6000:]
    report = tmp_path / "check.json"
    code, out = _run([sys.executable, str(_CASES), "check", case, str(report)], env, _REPO_ROOT)
    assert code == 0, out[-4000:]
    import json

    totals = json.loads(report.read_text())["totals"]
    assert totals["miss"] == 0 and totals["error"] == 0, out[-4000:]
    assert totals["hit"] >= (1 if case.startswith("mega_") else 40), totals
