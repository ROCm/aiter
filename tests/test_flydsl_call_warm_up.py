# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests of the FlyDSL call warm-up (aiter/aot/flydsl/call_warm_up.py,
call_signature.py, call_replay.py). No GPU and no replay process."""

import os

import pytest


@pytest.fixture(autouse=True)
def _fresh_warm_ups(monkeypatch):
    """What this process settled is keyed by signature alone: each test
    starts with none."""
    from aiter.aot.flydsl import call_warm_up

    monkeypatch.setattr(call_warm_up, "_settled", {})
    monkeypatch.setattr(call_warm_up, "_on_entry_by", {})


def test_a_call_stamp_holds_the_waiting_process_s_values(monkeypatch, tmp_path):
    """The replay process returns the names its sources name; the values
    are the parent's. What replay_env sets, drops or makes aiter derive
    (AITER_GPU_ARCHS from GPU_ARCHS) differs in the replay process by design
    and must not count, or every process of a multi-arch GPU_ARCHS replays
    again."""
    from aiter.aot.flydsl import aot_warm_up
    from aiter.aot.flydsl.common import replay_env

    (tmp_path / "op.py").write_text(
        'import os\nos.environ.get("AITER_GPU_ARCHS")\nos.getenv("GPU_ARCHS")\n'
        '"AITER_PICKS_A_KERNEL"\n'
    )
    monkeypatch.setattr(aot_warm_up, "_aiter_root", lambda: tmp_path)
    monkeypatch.setenv("GPU_ARCHS", "gfx942;gfx950")
    monkeypatch.setenv("AITER_GPU_ARCHS", "gfx942;gfx950")
    monkeypatch.setenv("AITER_PICKS_A_KERNEL", "1")
    child = replay_env("gfx950", 4)
    child["AITER_GPU_ARCHS"] = "gfx950"  # chip_info.get_gfx_list at import
    with monkeypatch.context() as m:
        m.setattr(os, "environ", child)
        answered = aot_warm_up.replay_deps(["op.py"], {})
    assert "env" not in answered
    assert {"AITER_GPU_ARCHS", "AITER_PICKS_A_KERNEL"} <= set(answered["env_names"])
    deps = aot_warm_up.with_parent_env(answered)
    assert deps["env"]["AITER_GPU_ARCHS"] == "gfx942;gfx950"
    assert deps["env"]["AITER_PICKS_A_KERNEL"] == "1"
    assert "GPU_ARCHS" not in deps["env"]  # picks no kernel
    assert aot_warm_up.deps_changed(deps) is None
    monkeypatch.setenv("AITER_PICKS_A_KERNEL", "2")
    assert aot_warm_up.deps_changed(deps)[0] == "env"


def test_a_replay_records_the_tables_it_looks_up_and_no_other_process_pays():
    """Only the replay process wraps the lookup, on the instance: the class
    (every other process, other instances) keeps its plain cached method."""
    from aiter.aot.flydsl import call_replay
    from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS

    plain = AITER_CONFIG.__dict__["get_config_file"]
    assert "get_config_file" not in AITER_CONFIGS.__dict__
    try:
        reads = call_replay._config_reads()
        assert call_replay._config_reads() is reads  # wrapped once
        path = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
        assert path in reads.values()
        assert any(key[0] == "AITER_CONFIG_FMOE" for key in reads)
        AITER_CONFIGS.get_config_file.cache_clear()  # as callers do
        assert AITER_CONFIG.__dict__["get_config_file"] is plain
    finally:
        AITER_CONFIGS.__dict__.pop("get_config_file", None)
        AITER_CONFIGS.__dict__.pop("_replay_reads", None)


def test_a_triton_launch_in_a_call_replay_does_nothing():
    """So the FlyDSL launches after a Triton op in the same call are reached."""
    import torch
    import triton
    import triton.language as tl

    from aiter.aot.flydsl.dry_run import dry_run

    @triton.jit
    def fill(out_ptr, n, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        tl.store(out_ptr + offsets, 1.0, mask=offsets < n)

    with dry_run("gfx950", 256, skip_triton=True):
        out = torch.empty(16, device="cuda")
        assert fill[(1,)](out, 16, BLOCK=16) is None
        assert out.shape == (16,)


def test_a_call_that_reaches_triton_s_driver_fails_its_replay():
    """Not a silent success with the FlyDSL launches after it unnamed."""
    from aiter.aot.flydsl import call_replay
    from aiter.aot.flydsl.dry_run import OtherBackend

    error = OtherBackend("Triton launcher is outside the FlyDSL AOT dry run")
    assert call_replay._verdict(error) == call_replay._FAILED


@pytest.fixture
def entry_name(monkeypatch):
    """A fresh entry name, forgotten after the test."""
    from aiter.aot.flydsl import call_warm_up

    name = "test_entry"
    yield name
    call_warm_up.ENTRIES.pop(name, None)
    call_warm_up._wrapped.pop(name, None)


def test_without_flydsl_entry_calls_pass_straight_on(monkeypatch, entry_name):
    """No frame is pushed at any call: there is no kernel to warm up."""
    import importlib.util

    import torch

    from aiter.aot.flydsl import call_warm_up

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "flydsl" else find_spec(name, *args),
    )
    monkeypatch.setattr(call_warm_up, "_ACTIVE", None)
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    monkeypatch.delenv("AITER_FLYDSL_AOT_WARM_UP", raising=False)
    frames = []

    @call_warm_up.replayed_entry(entry_name, tokens=("x",))
    def entry(x):
        frames.append(call_warm_up._local.call)
        return x

    entry(torch.empty(2))
    entry(torch.empty(3))
    assert call_warm_up._ACTIVE is False and frames == [None, None]


def test_a_gemm_entry_replays_every_tile_edge_on_host_queries():
    """The GEMM entries declare GEMM_REPLAY where they are defined."""
    import aiter.tuned_gemm  # noqa: F401  declares gemm_a16w16
    from aiter.aot.flydsl import call_warm_up

    entry = call_warm_up.ENTRIES["gemm_a16w16"]
    assert entry.tiles and entry.context == call_warm_up.HOST_CONTEXT


@pytest.mark.parametrize(
    "arch, grouped, preload",
    [
        ("gfx1250", True, False),
        ("gfx1250-strict", True, False),
        ("gfx1250", False, True),
        ("gfx950", True, True),
        ("gfx942", False, True),
    ],
)
def test_moe_call_skips_the_sort_helper_only_for_grouped_gfx1250(
    monkeypatch, arch, grouped, preload
):
    from aiter.aot.flydsl import call_warm_up, moe
    from aiter.aot.flydsl.call_signature import resolve
    from aiter.moev2.segments import grouped_gfx1250

    calls = []
    monkeypatch.setattr(moe, "_load_host_helpers", lambda *args: calls.append(args))
    monkeypatch.setattr(grouped_gfx1250, "enabled", lambda: grouped)
    cu = 304 if arch == "gfx942" else 256
    resolve(call_warm_up.MOE_REPLAY["prepare"])(arch, cu)
    assert calls == ([(arch, cu)] if preload else [])


def _moe_signature(quant_type):
    from aiter import ActivationType
    from aiter.aot.flydsl.call_signature import CallSignature, IntSpec, TensorSpec

    def weight(shape):
        return TensorSpec(shape, (None,) * 3, (2, 1, 0), "torch.float8_e4m3fn", "cuda")

    args = (
        ("w1", weight((8, 1024, 7168))),
        ("w2", weight((8, 7168, 512))),
        ("activation", IntSpec(ActivationType.Silu.value)),
        ("quant_type", IntSpec(quant_type.value)),
    )
    return CallSignature("fused_moe", "aiter.fused_moe", args, 64, (), 16)


def test_the_waiting_process_answers_the_blockscale_probe_for_the_call(
    monkeypatch,
):
    """On its device, for the call's dims and both xbf16 values; a call of
    another quant type asks nothing (and loads no asm module)."""
    import aiter
    from aiter import ActivationType, QuantType
    from aiter.aot.flydsl import call_replay
    from aiter.moev2.segments.defaults import BLOCK_SIZE_M

    asked = []

    def has_kernel(*args):
        asked.append(args)
        return int(args[1] == 0)

    monkeypatch.setattr(aiter, "fmoe_fp8_blockscale_g1u1_has_kernel", has_kernel)
    assert call_replay.moe_probe_answers(_moe_signature(QuantType.No)) == []
    assert asked == []
    answers = call_replay.moe_probe_answers(_moe_signature(QuantType.per_1x128))
    act = ActivationType.Silu.value
    assert answers == [
        [call_replay._BLOCKSCALE_PROBE, [act, 0, BLOCK_SIZE_M, 512, 7168], 1],
        [call_replay._BLOCKSCALE_PROBE, [act, 1, BLOCK_SIZE_M, 512, 7168], 0],
    ]


def test_a_replay_answers_a_device_probe_from_the_waiting_process_alone(
    monkeypatch,
):
    from aiter.aot.flydsl import call_replay

    monkeypatch.setattr(
        call_replay,
        "_PROBE_ANSWERS",
        {(call_replay._BLOCKSCALE_PROBE, (1, 0, 32, 512, 7168)): 1},
    )
    probe = call_replay._answered(call_replay._BLOCKSCALE_PROBE)
    assert probe(1, False, 32, 512, 7168) == 1
    with pytest.raises(call_replay.UnansweredProbe) as raised:
        probe(1, True, 32, 512, 7168)
    assert call_replay._verdict(raised.value) == call_replay._FAILED


def test_the_replay_child_calls_the_imported_module_s_main(tmp_path):
    """Not a second copy run as __main__: the hooks an entry names
    (host_context) read the globals of the module as imported."""
    import subprocess
    import sys

    from aiter.aot.flydsl import aot_warm_up

    (tmp_path / "child_mod.py").write_text(
        "import sys\n"
        "def main():\n"
        "    print(__name__, sys.modules[__name__].main is main, sys.argv[1:])\n"
    )
    out = subprocess.run(
        [sys.executable, aot_warm_up._CHILD, str(tmp_path), str(os.getpid())]
        + ["child_mod", "--x", "1"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.splitlines()[0] == "child_mod True ['--x', '1']"


def test_a_replay_s_signature_file_carries_the_probe_answers(
    replay_process, monkeypatch, entry_name
):
    import dataclasses
    import json
    import time
    from pathlib import Path

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setitem(
        call_warm_up.ENTRIES,
        entry_name,
        call_warm_up.Entry(entry_name, "m", "f", probes=f"{__name__}:_answers"),
    )
    given = []

    def run_replay(*args, **kwargs):
        argv = args[4]
        spec = argv[argv.index("--spec") + 1]
        given.append(json.loads(Path(spec).read_text())["probes"])
        return 0, 0.0, ["replay"], replay_process.stamp.with_suffix(".log")

    monkeypatch.setattr(aot_warm_up, "run_replay", run_replay)
    signature = dataclasses.replace(_signature(), entry=entry_name)
    call_warm_up._replay_process(
        signature, replay_process.stamp, "gfx950", 256, time.time() + 100
    )
    assert given == [_answers(signature)]


def _answers(signature):
    return [["a_probe", [len(signature.entry)], 1]]


def _refuse(m):
    raise ValueError(f"M={m} is not supported")


def _c_error(m):
    return int("not a number")  # raised by C code


def _reraise_c_error(m):
    try:
        return int("not a number")
    except ValueError:  # noqa: TRY203  the re-raise is the case
        raise  # the C error, passed on


def _raise_from_c_error(m):
    try:
        return int("not a number")
    except ValueError as error:
        raise ValueError(f"M={m} is not supported") from error


def _in_module(function, module: str):
    """``function`` as if defined in the module ``module``."""
    import types

    return types.FunctionType(
        function.__code__, {"__name__": module, "__builtins__": __builtins__}
    )


@pytest.mark.parametrize(
    "module, function, verdict",
    [
        ("aiter.some_op", _refuse, "refused"),
        ("aiter.some_op", _c_error, "failed"),
        ("aiter.jit.core_like", _refuse, "failed"),  # passes on a C++ error
        ("aiter.aot.flydsl.helper", _refuse, "failed"),
        ("torch.some_module", _refuse, "failed"),
        # Read from the bytecode at the innermost frame's last instruction: a
        # bare ``raise`` leaves it at the C call it passes on, a new raise
        # (``from`` the C error too) at the raise.
        ("aiter.some_op", _reraise_c_error, "failed"),
        ("aiter.some_op", _raise_from_c_error, "refused"),
    ],
)
def test_only_a_raise_of_aiter_host_code_refuses_an_m(module, function, verdict):
    from aiter.aot.flydsl import call_replay

    try:
        _in_module(function, module)(3)
    except ValueError as error:
        assert call_replay._verdict(error) == verdict
    else:
        raise AssertionError("no error")


@pytest.fixture
def warming(monkeypatch):
    """Warm-ups recorded instead of replayed, in a process that warms up."""
    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setattr(call_warm_up, "_ACTIVE", True)
    monkeypatch.delenv(aot_warm_up.ENV, raising=False)
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    monkeypatch.setattr(call_warm_up, "_settled", {})
    asked = []

    def warm_up_signature(signature):
        asked.append(signature)
        settled = (aot_warm_up.WARMED_UP, signature)
        call_warm_up._settled[signature.digest()] = settled
        return settled

    monkeypatch.setattr(call_warm_up, "warm_up_signature", warm_up_signature)
    return asked


def test_an_instance_warms_up_at_its_first_launch_that_misses(warming, entry_name):
    """Not when it is made: an instance whose entries are on disk replays
    nothing."""
    from aiter.aot.flydsl import call_warm_up

    @call_warm_up.replayed_instance(entry_name)
    class Op:
        def __init__(self, dim: int):
            self.dim = dim

        def forward(self, miss: bool):
            return call_warm_up.warm_up_launch() if miss else None

    op = Op(64)
    op.forward(miss=False)
    assert warming == []
    signature = op.forward(miss=True)
    assert [s.entry for s in warming] == [entry_name]
    assert signature is warming[0]
    assert op.forward(miss=True) is signature  # settled once per instance
    assert len(warming) == 1


def test_an_instance_whose_warm_up_did_not_settle_tries_again(
    warming, monkeypatch, entry_name
):
    """A warm-up that settled nothing (COMPILE_ONLY, an error) is not kept
    for the instance: a long-lived one tries again at a later miss."""
    from aiter.aot.flydsl import call_warm_up

    real = call_warm_up.warm_up_signature
    answers = [None]
    monkeypatch.setattr(
        call_warm_up,
        "warm_up_signature",
        lambda signature: answers.pop() if answers else real(signature),
    )

    @call_warm_up.replayed_instance(entry_name)
    class Op:
        def __init__(self, dim: int):
            self.dim = dim

        def forward(self):
            return call_warm_up.warm_up_launch()

    op = Op(64)
    assert op.forward() is None and warming == []
    assert op.forward() is warming[0]


def _signature():
    from aiter.aot.flydsl.call_signature import CallSignature

    return CallSignature("an_entry", "a_module", (), 8, (), 16)


def test_a_replay_slot_that_does_not_come_free_in_time_is_not_taken(
    tmp_path, monkeypatch
):
    """No replay beside the others once the deadline passed."""
    import fcntl
    import time

    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setattr(os, "cpu_count", lambda: 64)  # one slot
    with open(tmp_path / "slot0.lock", "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with aot_warm_up.replay_slot(tmp_path, time.time() + 0.3) as held:
            assert held is False
    with aot_warm_up.replay_slot(tmp_path, time.time() + 0.3) as held:
        assert held is True


@pytest.fixture
def replay_process(tmp_path, monkeypatch):
    """_replay_process with the replay recorded (its code: ``state.code``)."""
    import contextlib
    from pathlib import Path
    from types import SimpleNamespace

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    state = SimpleNamespace(slot=True, code=1, runs=0, stamp=tmp_path / "c.done")

    @contextlib.contextmanager
    def replay_slot(directory, deadline):
        yield state.slot

    def run_replay(*args, **kwargs):
        state.runs += 1
        code = state.code
        if code == 0:
            argv = args[4]
            results = argv[argv.index("--results") + 1]
            Path(results).write_text('{"code": 0, "deps": {}, "seconds": 1.0}')
        log = state.stamp.with_suffix(".log")
        log.write_text("the replay's output\n")
        return code, 0.0, ["replay"], log

    monkeypatch.setattr(aot_warm_up, "replay_slot", replay_slot)
    monkeypatch.setattr(aot_warm_up, "run_replay", run_replay)
    monkeypatch.setattr(aot_warm_up, "replay_deps", lambda *a, **k: {})
    state.run = lambda deadline: call_warm_up._replay_process(
        _signature(), state.stamp, "gfx950", 256, deadline
    )
    state.failed = lambda: state.stamp.with_suffix(".failed").exists()
    return state


@pytest.mark.parametrize("slot", [False, True])
def test_a_slot_wait_past_the_deadline_skips_and_a_timed_out_replay_fails(
    replay_process, slot
):
    """Waiting records nothing; a replay that ran and timed out (with the
    full timeout of its own, the deadline past) leaves a ``.failed`` file."""
    import time

    from aiter.aot.flydsl import aot_warm_up

    replay_process.slot = slot
    replay_process.code = "timed out after 100 s"
    outcome = replay_process.run(time.time())
    assert outcome == (aot_warm_up.FAILED if slot else aot_warm_up.SKIPPED)
    assert replay_process.runs == int(slot) and replay_process.failed() == slot
    assert not list(replay_process.stamp.parent.glob("*.call"))  # read by it alone


@pytest.mark.parametrize("same_path", [True, False])
def test_a_stamp_holds_only_for_its_table_where_it_was_read_and_is_kept(
    tmp_path, monkeypatch, same_path
):
    """A stamp of a changed table, or of another install's table path, does
    not hold, and is kept: the call's stamps are pruned when it is stamped."""
    import json

    from aiter.aot.flydsl import aot_warm_up

    table = tmp_path / "tuned.csv"
    table.write_text("M,N,K\n1,2,3\n")
    monkeypatch.setattr(aot_warm_up, "_config_file", lambda config, set_to: str(table))
    deps = aot_warm_up.replay_deps([], {("AITER_CONFIG_X", "d", "t"): str(table)})
    assert deps["tables"][0]["path"] == str(table)
    stamp = tmp_path / "call-e-1.done"
    held = tmp_path / "call-e-1.abc.done"
    if not same_path:
        deps["tables"][0]["path"] = "/another/install/tuned.csv"
    held.write_text(json.dumps({"command": "x", "deps": deps}))
    assert (aot_warm_up.valid_stamp(stamp) == held) == same_path
    table.write_text("M,N,K\n1,2,34\n")
    assert aot_warm_up.valid_stamp(stamp) is None and held.exists()


def test_a_stamp_check_hashes_a_table_again_only_once_it_changed(tmp_path):
    import hashlib

    from aiter.aot.flydsl import aot_warm_up

    table = tmp_path / "tuned.csv"
    table.write_text("M\n1\n")
    read = []
    real = aot_warm_up._read_digest
    aot_warm_up._read_digest = lambda path: (read.append(path), real(path))[1]
    try:
        first = aot_warm_up._file_digest(str(table))
        assert aot_warm_up._file_digest(str(table)) == first and len(read) == 1
        table.write_text("M\n1\n2\n")
        expected = hashlib.sha256(table.read_bytes()).hexdigest()
        assert aot_warm_up._file_digest(str(table)) == expected and len(read) == 2
    finally:
        aot_warm_up._read_digest = real
    assert aot_warm_up._file_digest(str(tmp_path / "gone.csv")) is None


def test_a_stamped_signature_is_validated_once(tmp_path, monkeypatch, entry_name):
    """A process that finds the stamp checks it once, and settles the
    signature for the rest of the process."""
    import dataclasses

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setitem(
        call_warm_up.ENTRIES, entry_name, call_warm_up.Entry(entry_name, "m", "f")
    )
    monkeypatch.setattr(aot_warm_up, "_replay_device", lambda what: ("gfx950", 256))
    monkeypatch.setattr(call_warm_up, "_stamp_of", lambda s: tmp_path / "c.done")
    monkeypatch.setattr(call_warm_up, "_settled", {})
    checks = []

    def valid_stamp(stamp):
        checks.append(stamp)
        return tmp_path / "c.abc.done"

    monkeypatch.setattr(aot_warm_up, "valid_stamp", valid_stamp)
    signature = dataclasses.replace(_signature(), entry=entry_name)
    settled = (aot_warm_up.ALREADY_WARMED_UP, signature)
    assert call_warm_up.warm_up_signature(signature) == settled
    assert call_warm_up.warm_up_signature(signature) == settled
    assert len(checks) == 1


@pytest.mark.parametrize("code", [0, 1])
def test_a_stamped_replay_leaves_no_lock_or_log_behind(
    replay_process, monkeypatch, code
):
    """Per signature, they would pile up in the cache directory; a failed
    replay keeps both (its warning names the log)."""
    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    replay_process.code = code
    stamp = replay_process.stamp
    outcome = call_warm_up._replay(_signature(), stamp, "gfx950", 256)
    assert outcome == (aot_warm_up.WARMED_UP if code == 0 else aot_warm_up.FAILED)
    left = {p.suffix for p in stamp.parent.iterdir()}
    if code == 0:
        assert left == {".done"}
    else:
        assert left == {".failed", ".lock", ".log"}


def test_a_failure_is_written_whole(tmp_path, monkeypatch):
    """Other ranks read the count of tries in a .failed file: a partial read
    would start the count over."""
    from aiter.aot.flydsl import aot_warm_up

    stamp = tmp_path / "c.done"
    replaced = []
    replace = os.replace
    monkeypatch.setattr(
        os, "replace", lambda src, dst: (replaced.append(dst), replace(src, dst))
    )
    for tries in (1, 2):
        aot_warm_up.stamp_replay(stamp, "a call", 1, 1.0, ["replay"], tmp_path / "log")
        assert aot_warm_up._tries(stamp.with_suffix(".failed")) == tries
    assert replaced == [stamp.with_suffix(".failed")] * 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.failed"]


def test_the_wait_for_a_replay_s_lock_ends_at_the_shared_deadline(tmp_path):
    """Not at a timeout of its own from when the wait began."""
    import fcntl
    import time

    from aiter.aot.flydsl import aot_warm_up

    stamp = tmp_path / "c.done"
    with open(stamp.with_suffix(".lock"), "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        started = time.time()
        with aot_warm_up.stamp_lock(stamp, deadline=started + 0.3) as held:
            assert held is False
        assert time.time() - started < 5


def test_a_cache_directory_has_few_replay_slots(tmp_path, monkeypatch):
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setattr(os, "cpu_count", lambda: 1024)
    monkeypatch.setenv(aot_warm_up._JOBS_ENV, "1")
    with aot_warm_up.replay_slot(tmp_path, 0.0) as held:
        assert held
    assert len(list(tmp_path.glob("slot*.lock"))) == aot_warm_up._MAX_SLOTS


def test_a_pinned_rank_counts_the_slots_of_the_host(tmp_path, monkeypatch):
    """Every rank of the host shares the directory's slots: each counts the
    same number, whatever it is pinned to or its job count."""
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setattr(os, "cpu_count", lambda: 256)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    monkeypatch.setenv(aot_warm_up._JOBS_ENV, "1")  # nor its job count
    with aot_warm_up.replay_slot(tmp_path, 0.0) as held:
        assert held
    assert len(list(tmp_path.glob("slot*.lock"))) == 4  # 128 CPUs / 32 workers


@pytest.mark.parametrize(
    "name", ["AITER_FLYDSL_AOT_WARM_UP_SHAPES", "AITER_FLYDSL_AOT_WARM_UP"]
)
def test_one_switch_turns_every_call_warm_up_off(monkeypatch, name):
    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.delenv(aot_warm_up.ENV, raising=False)
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    monkeypatch.delenv(call_warm_up.SWITCH, raising=False)
    assert call_warm_up._enabled()
    monkeypatch.setenv(name, "0")
    assert not call_warm_up._enabled()


@pytest.mark.parametrize("framed", [False, True])
def test_a_flydsl_compile_is_checked_only_inside_an_entry_call(monkeypatch, framed):
    """Outside every entry call there is nothing to warm up or to check."""
    from aiter.aot.flydsl import call_warm_up

    checked = []
    monkeypatch.setattr(
        call_warm_up, "check_launch", lambda *args: checked.append(args)
    )
    watched = call_warm_up._watcher(lambda: "compiled", "compile")
    monkeypatch.setattr(call_warm_up._local, "call", [None] * 5 if framed else None)
    assert watched() == "compiled"
    assert checked == ([("(compile)", "compile")] if framed else [])


def test_strict_mode_alone_does_not_watch_or_note_calls(monkeypatch, entry_name):
    """Without the warm-up no call is warmed up, so strict mode has nothing
    to raise for: calls pass straight on."""
    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setattr(call_warm_up, "_ACTIVE", None)
    monkeypatch.setenv(aot_warm_up.ENV, "0")
    monkeypatch.setenv(call_warm_up.STRICT_ENV, "1")
    monkeypatch.setattr(call_warm_up, "watch_flydsl", lambda: 1 / 0)
    assert call_warm_up._activate() is False


def test_a_miss_inside_a_warmed_up_call_says_the_warm_up_did_not_build_it(
    monkeypatch,
):
    """Told by the caller: a miss or a compile was not built, a trace
    cannot be spared."""
    from aiter.aot.flydsl import call_warm_up

    signature = _signature()
    logged = []
    monkeypatch.setattr(call_warm_up, "warm_up_launch", lambda settle: signature)
    monkeypatch.setattr(call_warm_up, "_logged", set())
    monkeypatch.setattr(call_warm_up.logger, "warning", logged.append)
    monkeypatch.delenv(call_warm_up.STRICT_ENV, raising=False)
    call_warm_up.check_launch("k1", "miss")
    call_warm_up.check_launch("k2", "trace")
    assert "did not build it" in logged[0]
    assert "cannot spare a process the trace" in logged[1]


def test_a_call_with_no_tokens_has_no_signature():
    """Else sizes derived from M (fused_moe_impl's _config_shape) would be
    captured as fixed values."""
    import torch

    from aiter.aot.flydsl import call_warm_up
    from aiter.aot.flydsl.call_signature import Unreplayable, capture

    entry = call_warm_up.Entry("e", "m", "f", tokens=("x",), scaled=(("shape", 0),))
    bound = {"x": torch.empty(0, 4), "shape": (0, 1)}
    with pytest.raises(Unreplayable):
        capture("e", entry, bound, (), 16)
    bound = {"x": torch.empty(3, 4), "shape": (3, 1)}
    assert capture("e", entry, bound, (), 16).m == 3


@pytest.mark.parametrize(
    "x_scale, a_scale, ambiguous",
    [
        ((1, 1), None, True),  # per tensor, or one token's scale
        ((1,), None, True),
        (None, (1, 1), True),
        (None, None, False),
        ((1, 4), (1, 4, 1), False),  # more than one element: not ambiguous
    ],
)
def test_a_one_token_call_with_a_one_element_token_argument_waits(
    x_scale, a_scale, ambiguous
):
    """At M=1 a one-element scale could be per tensor or per token; the
    replay would remake it with M rows at every M, and a later call would
    make a second signature."""
    import torch

    from aiter.aot.flydsl import call_warm_up
    from aiter.aot.flydsl.call_signature import Unreplayable, capture

    entry = call_warm_up.Entry(
        "e", "m", "f", tokens=("x", "x_scale"), maybe_tokens=("a_scale",)
    )

    def bound(m, x_scale, a_scale):
        return {
            "x": torch.empty(m, 8),
            "x_scale": None if x_scale is None else torch.empty(x_scale),
            "a_scale": None if a_scale is None else torch.empty(a_scale),
        }

    if ambiguous:
        with pytest.raises(Unreplayable, match="one element at M=1"):
            capture("e", entry, bound(1, x_scale, a_scale), (), 16)
    else:
        assert capture("e", entry, bound(1, x_scale, a_scale), (), 16).m == 1
    # The call of more tokens tells them apart: a per-tensor scale is fixed.
    signature = capture("e", entry, bound(2, (1, 1), None), (), 16)
    assert dict(signature.args)["x_scale"].token_dim is None


def test_a_call_is_described_by_the_device_its_tokens_are_on(monkeypatch):
    import torch

    from aiter.aot.flydsl import call_warm_up

    class OnDevice1(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 1)

    entry = call_warm_up.Entry("e", "m", "f", tokens=("x",))
    on_1 = torch.empty(2, 4, device="cpu").as_subclass(OnDevice1)
    assert call_warm_up._call_device(entry, {"x": on_1}) == 1
    cpu = torch.empty(2, 4, device="cpu")  # whatever the default device
    assert call_warm_up._call_device(entry, {"x": cpu}) is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        call_warm_up, "_device_info_cached", lambda index: (("index", index),)
    )
    assert call_warm_up._device_info(1) == (("index", 1),)


def test_a_call_on_another_device_than_the_current_one_is_not_warmed_up(
    monkeypatch, entry_name
):
    """The AOT cache files entries under the current device's arch."""
    import dataclasses

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setitem(
        call_warm_up.ENTRIES, entry_name, call_warm_up.Entry(entry_name, "m", "f")
    )
    monkeypatch.setattr(aot_warm_up, "_replay_device", lambda what: ("gfx950", 256))
    signature = dataclasses.replace(
        _signature(), entry=entry_name, device=(("arch", "gfx942"), ("cu_num", 304))
    )
    assert call_warm_up._pending(signature) == aot_warm_up.SKIPPED


# --- Coordination of call replays: threads, processes (file locks), stamps.


def test_two_threads_that_meet_a_signature_run_one_replay(replay_process, monkeypatch):
    """Each thread opens the lock file itself, as another process would:
    one replays, the other waits on the lock and finds the stamp."""
    import threading
    import time

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    replay_process.code = 0
    run_replay = aot_warm_up.run_replay

    def slow(*args, **kwargs):
        time.sleep(0.5)
        return run_replay(*args, **kwargs)

    monkeypatch.setattr(aot_warm_up, "run_replay", slow)
    outcomes = []

    def replay():
        stamp = replay_process.stamp
        outcomes.append(call_warm_up._replay(_signature(), stamp, "gfx950", 256))

    threads = [threading.Thread(target=replay) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert replay_process.runs == 1
    assert sorted(outcomes) == sorted(
        [aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP]
    )


def test_a_waiter_takes_the_replay_over_from_a_process_that_ended_without_it(
    replay_process,
):
    """The holder of the lock let it go with nothing stamped (it was
    stopped, or skipped): the waiter runs the replay itself."""
    import fcntl
    import threading

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    replay_process.code = 0
    stamp = replay_process.stamp
    other = open(stamp.with_suffix(".lock"), "a")  # noqa: SIM115  closed below
    fcntl.flock(other, fcntl.LOCK_EX)
    threading.Timer(0.5, other.close).start()  # ends without a stamp
    outcome = call_warm_up._replay(_signature(), stamp, "gfx950", 256)
    assert outcome == aot_warm_up.WARMED_UP and replay_process.runs == 1


def test_threads_of_one_process_settle_a_signature_once(monkeypatch, entry_name):
    """The per-process lock: a thread that waited for it asks again before
    it looks for a stamp or a replay."""
    import threading
    import time

    from aiter.aot.flydsl import aot_warm_up, call_warm_up

    monkeypatch.setattr(call_warm_up, "_settled", {})
    pending = []

    def _pending(signature):
        pending.append(signature)
        time.sleep(0.3)
        return aot_warm_up.ALREADY_WARMED_UP

    monkeypatch.setattr(call_warm_up, "_pending", _pending)
    outcomes = []
    threads = [
        threading.Thread(
            target=lambda: outcomes.append(call_warm_up.warm_up_signature(_signature()))
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(pending) == 1
    assert outcomes == [(aot_warm_up.ALREADY_WARMED_UP, _signature())] * 4


@pytest.mark.parametrize("appears", [".abc.done", ".failed"])
def test_a_wait_for_the_lock_ends_once_another_process_ran_the_replay(
    tmp_path, appears
):
    """A stamp or a failure newer than the wait: the waiter goes on without
    the lock, long before the deadline."""
    import fcntl
    import threading
    import time

    from aiter.aot.flydsl import aot_warm_up

    stamp = tmp_path / "c.done"
    since = time.time()
    with open(stamp.with_suffix(".lock"), "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        threading.Timer(
            0.3, lambda: (tmp_path / f"c{appears}").write_text("1 x\n")
        ).start()
        with aot_warm_up.stamp_lock(stamp, since=since, deadline=since + 60) as held:
            assert held is False
    assert time.time() - since < 10


def _stamped_deps(tmp_path, monkeypatch):
    """Deps of a call stamp under a source ``op.py`` and AITER_PICKS=1."""
    from aiter.aot.flydsl import aot_warm_up

    (tmp_path / "op.py").write_text('"AITER_PICKS"\n')
    monkeypatch.setattr(aot_warm_up, "_aiter_root", lambda: tmp_path)
    monkeypatch.setattr(aot_warm_up, "_source_digest", aot_warm_up._read_digest)
    monkeypatch.setenv("AITER_PICKS", "1")
    return aot_warm_up.with_parent_env(aot_warm_up.replay_deps(["op.py"], {}))


@pytest.mark.parametrize("change", ["none", "env", "sources", "unreadable"])
def test_a_call_stamp_holds_while_its_deps_do(tmp_path, monkeypatch, change):
    """One that no longer holds (variables, sources, a torn file) is kept:
    the call's stamps are pruned when it is stamped."""
    import json

    from aiter.aot.flydsl import aot_warm_up

    deps = _stamped_deps(tmp_path, monkeypatch)
    stamp = tmp_path / "w" / "call-e-1.done"
    stamp.parent.mkdir()
    held = stamp.with_suffix(".abc.done")
    held.write_text(json.dumps({"command": "x", "deps": deps}))
    if change == "env":
        monkeypatch.setenv("AITER_PICKS", "2")
    elif change == "sources":
        (tmp_path / "op.py").write_text('"AITER_PICKS"  # edited\n')
    elif change == "unreadable":
        held.write_text('{"deps": ')
    valid = aot_warm_up.valid_stamp(stamp)
    assert (valid == held) == (change == "none")
    assert held.exists()
    assert aot_warm_up._stamped(stamp) == (
        aot_warm_up.ALREADY_WARMED_UP if change == "none" else None
    )


@pytest.mark.parametrize(
    "tries, age, change, outcome",
    [
        (1, 0, None, "failed"),  # just failed: not at once again
        (1, 7200, None, None),  # the retry wait passed: run again
        (3, 7200, None, "failed"),  # out of tries
        (1, 0, "sources", None),  # the sources it failed under changed
        # ... out of tries all the same: installs sharing the directory each
        # see the other's failure as of other sources or variables
        (3, 0, "sources", "failed"),
        (1, 0, "env", None),  # another environment's failure, tries left
        (3, 0, "env", "failed"),  # ... none left
    ],
)
def test_a_failed_call_replay_is_run_again_after_the_wait_or_a_change(
    tmp_path, monkeypatch, tries, age, change, outcome
):
    import json
    import time

    from aiter.aot.flydsl import aot_warm_up

    deps = _stamped_deps(tmp_path, monkeypatch)
    monkeypatch.delenv(aot_warm_up._RETRY_ENV, raising=False)  # 3600 s
    stamp = tmp_path / "call-e-1.done"
    failed = stamp.with_suffix(".failed")
    failed.write_text(f"{tries} a call: exit 1\n{json.dumps(deps)}\n")
    then = time.time() - age
    os.utime(failed, (then, then))
    if change == "env":
        monkeypatch.setenv("AITER_PICKS", "2")
    elif change == "sources":
        (tmp_path / "op.py").write_text('"AITER_PICKS"  # edited\n')
    assert aot_warm_up._stamped(stamp) == outcome


@pytest.mark.parametrize("given", [False, True])
def test_a_whole_graph_moe_without_tokens_answers_the_caller_s_output(given):
    from types import SimpleNamespace

    import torch

    from aiter.moev2.segments.whole_graph import WholeGraph

    class Call(dict):
        model_dim = 8

    output = torch.empty(0, 8, dtype=torch.bfloat16) if given else None
    run = SimpleNamespace(
        c=Call(hidden_states=torch.empty(0, 8, dtype=torch.bfloat16), output=output),
        metadata=SimpleNamespace(full_impl=object()),
        values={},
        dtype=torch.bfloat16,
        device="cpu",
    )
    WholeGraph.execute(SimpleNamespace(name="whole_graph"), run, None)
    out = run.values["out"]
    assert out.shape == (0, 8) and out.dtype == torch.bfloat16
    assert (out is output) == given


@pytest.mark.parametrize("lands", [True, False])
def test_an_instance_replay_builds_each_absent_entry_once_then_checks(
    monkeypatch, capsys, lands
):
    """As a function's: named once, each absent entry built in a job of its
    own, which says whether it is then on disk; one that is not fails the
    replay, with the job's error."""
    from types import SimpleNamespace

    from aiter.aot.flydsl import call_replay

    calls = []

    def point(m=None, only=None):
        calls.append((m, only))
        if only:
            if lands:
                return {"m": m, "entries": only}
            return {"m": m, "entries": [], "error": "RuntimeError: export failed"}
        entries = [["c", "a"], ["c", "b"]]
        return {"m": m, "entries": entries, "kernels": [], "absent": entries}

    monkeypatch.setattr(call_replay, "_replay_point", point)
    monkeypatch.setattr(
        call_replay,
        "run_jobs_parallel",
        lambda fn, jobs: [{**fn(**job), "compile_time": 0.0} for job in jobs],
    )
    monkeypatch.setattr(call_replay, "_merge_deps", lambda result: None)
    monkeypatch.setattr(call_replay, "_note_deps", lambda: None)
    ok = call_replay._replay(SimpleNamespace(m=4), SimpleNamespace(kind="instance"))
    assert ok == lands
    assert sorted(only for _, only in calls if only) == [[["c", "a"]], [["c", "b"]]]
    assert {m for m, _ in calls} == {None}
    assert ("export failed" in capsys.readouterr().out) != lands


def test_a_call_binds_by_name_with_defaults_and_its_extra_keywords():
    import inspect

    from aiter.aot.flydsl.call_signature import Unreplayable, bind

    def entry(a, b=2, *rest, c=3, **extra):
        pass

    signature = inspect.signature(entry)
    assert bind(signature, (1,), {"z": 5, "y": 4}) == {
        "a": 1,
        "b": 2,
        "c": 3,
        "y": 4,
        "z": 5,
    }
    with pytest.raises(Unreplayable):
        bind(signature, (1, 2, 9), {})


def test_a_stamp_does_not_hold_the_install_s_asm_directory(tmp_path, monkeypatch):
    """aiter.jit.core sets AITER_ASM_DIR to the install's own path: two
    installs sharing a cache directory would never share a stamp."""
    from aiter.aot.flydsl import aot_warm_up

    (tmp_path / "op.py").write_text('os.environ["AITER_ASM_DIR"]\n"AITER_PICKS"\n')
    monkeypatch.setattr(aot_warm_up, "_aiter_root", lambda: tmp_path)
    monkeypatch.setenv("AITER_ASM_DIR", "/one/install/hsa/")
    deps = aot_warm_up.with_parent_env(aot_warm_up.replay_deps(["op.py"], {}))
    assert "AITER_PICKS" in deps["env"] and "AITER_ASM_DIR" not in deps["env"]


def test_a_nested_entry_pushes_a_frame_only_outside_entry_calls(monkeypatch):
    """fused_moe_ calls _fused_moe_impl unwrapped inside fused_moe, whose
    warm-up replays what it launches, and with the warm-up off."""
    from aiter.aot.flydsl import call_warm_up

    monkeypatch.setattr(call_warm_up, "_ACTIVE", True)
    assert call_warm_up.nested_frame_needed()
    monkeypatch.setattr(call_warm_up._local, "call", [None, None, (), {}, None])
    assert not call_warm_up.nested_frame_needed()
    monkeypatch.setattr(call_warm_up._local, "call", None)
    monkeypatch.setattr(call_warm_up, "_ACTIVE", False)
    assert not call_warm_up.nested_frame_needed()


def test_an_outermost_entry_pushes_a_frame_only_outside_entry_calls(entry_name):
    """An entry beneath a custom op whose public caller is an entry: inside
    that call the caller's warm-up replays what it launches."""
    from aiter.aot.flydsl import call_warm_up

    inner_name = f"{entry_name}_op"
    frames = []

    @call_warm_up.replayed_entry(inner_name, tokens=("x",), outermost=True)
    def inner(x):
        frames.append(call_warm_up._local.call)
        return x

    @call_warm_up.replayed_entry(entry_name, tokens=("x",))
    def outer(x):
        return inner(x)

    try:
        call_warm_up._ACTIVE, active = True, call_warm_up._ACTIVE
        outer(1)
        inner(2)
    finally:
        call_warm_up._ACTIVE = active
        call_warm_up.ENTRIES.pop(inner_name, None)
        call_warm_up._wrapped.pop(inner_name, None)
    assert frames[0][1][0].name == entry_name and frames[0][0] is None
    assert frames[1][1][0].name == inner_name and frames[1][0] is None


def _small_moe_call():
    import torch

    torch.manual_seed(0)
    return (
        torch.randn(4, 64, dtype=torch.bfloat16),
        torch.randn(8, 128, 64, dtype=torch.bfloat16),
        torch.randn(8, 64, 64, dtype=torch.bfloat16),
        torch.rand(4, 2),
        torch.randint(0, 8, (4, 2), dtype=torch.int32),
    )


@pytest.mark.parametrize("shared", [False, True], ids=["routed", "fhmoe"])
@pytest.mark.parametrize("backend", [None, "eager", "aot_eager"])
def test_a_fused_moe_call_warms_up_once_eager_or_compiled(
    warming, monkeypatch, backend, shared
):
    """Eager, the fused_moe entry warms a call up and the op entries beneath
    it note nothing. Under torch.compile dynamo traces the public wrapper
    away and only the custom op's body runs: its entry (fused_moe_op, or
    fhmoe_op for shared experts) warms the call up there, with no graph
    break and no recompile once the first call activated the warm-up (CPU,
    the first launch stubbed as a miss)."""
    import torch
    from torch._dynamo.testing import CompileCounterWithBackend

    from aiter import fhmoe
    from aiter import fused_moe as fm
    from aiter.aot.flydsl import call_warm_up

    class Launched(Exception):
        pass

    def first_launch(*args, **kwargs):  # where the op's work starts: a miss
        call_warm_up.warm_up_launch()
        raise Launched

    if shared:
        monkeypatch.setattr(fhmoe, "_fhmoe_impl", first_launch)
    else:
        monkeypatch.setattr(fm, "pop_presorted_moe", first_launch)
    monkeypatch.setattr(call_warm_up, "_ACTIVE", None)  # a fresh process

    def activate():
        call_warm_up._ACTIVE = True
        return True

    monkeypatch.setattr(call_warm_up, "_activate", activate)
    call = _small_moe_call()  # one signature: alignment is part of it
    kwargs = {}
    if shared:
        w1, w2 = call[1], call[2]
        kwargs = {
            "shared_w1": w1[0],
            "shared_w2": w2[0],
            "shared_w1_scale": torch.ones(1),
            "shared_w2_scale": torch.ones(1),
        }

    def moe(h, w1, w2, topk_weight, topk_ids):
        return fm.fused_moe(h, w1, w2, topk_weight, topk_ids, **kwargs)

    counter = None
    if backend is not None:
        torch._dynamo.reset()
        counter = CompileCounterWithBackend(backend)
        moe = torch.compile(moe, backend=counter, fullgraph=True)
    try:
        for _ in range(2):
            with pytest.raises(Launched):
                moe(*call)
    finally:
        if backend is not None:
            torch._dynamo.reset()
    # Each call settles its one signature (the real warm_up_signature
    # replays it once per process); the op's entry is not a second one.
    entry = "fhmoe_op" if shared else "fused_moe_op"
    entry = "fused_moe" if backend is None else entry
    assert [s.entry for s in warming] == [entry, entry]
    assert warming[0].digest() == warming[1].digest()
    if counter is not None:
        assert counter.frame_count == 1  # traced once, no recompile


def test_an_entry_call_asks_dynamo_before_it_reads_any_state(monkeypatch, entry_name):
    """Under torch.compile the wrapper reads no global: a guard on _ACTIVE
    would recompile the graph when the first eager call sets it."""
    import dis

    from aiter.aot.flydsl import call_warm_up

    @call_warm_up.replayed_entry(entry_name, tokens=("x",))
    def entry(x):
        return x + 1

    read = [i.argval for i in dis.get_instructions(entry) if i.opname == "LOAD_GLOBAL"]
    assert read.index("_compiling") < read.index("_ACTIVE")
    monkeypatch.setattr(call_warm_up, "_compiling", lambda: True)
    assert entry(1) == 2 and call_warm_up._local.call is None


def test_only_replays_started_count_toward_an_entry_s_cap(monkeypatch):
    """A model with many GEMM shapes finds most of them stamped: those do
    not use up the entry's replays."""
    from collections import Counter

    from aiter.aot.flydsl import aot_warm_up, call_warm_up
    from aiter.aot.flydsl.call_signature import CallSignature

    monkeypatch.setattr(call_warm_up, "_MAX_REPLAYS", 2)
    monkeypatch.setattr(call_warm_up, "_replays_started", Counter())
    monkeypatch.setattr(call_warm_up, "_logged", set())
    stamped = {0, 1, 2, 3}
    monkeypatch.setattr(
        call_warm_up,
        "_pending",
        lambda sig: (
            aot_warm_up.ALREADY_WARMED_UP
            if sig.args[0][1] in stamped
            else ("stamp", "gfx950", 256)
        ),
    )
    monkeypatch.setattr(call_warm_up, "_replay", lambda *a: aot_warm_up.WARMED_UP)
    outcomes = [
        call_warm_up._warm_up(CallSignature("e", "m", (("k", i),), 8, (), 16))[0]
        for i in range(7)
    ]
    assert outcomes == [aot_warm_up.ALREADY_WARMED_UP] * 4 + [
        aot_warm_up.WARMED_UP,
        aot_warm_up.WARMED_UP,
        aot_warm_up.SKIPPED,
    ]


@pytest.mark.parametrize("value, replayed", [("1", 1), ("0", 4), ("-1", 4), ("x", 2)])
def test_the_replay_cap_follows_its_variable(monkeypatch, value, replayed):
    """AITER_FLYDSL_AOT_MAX_REPLAYS sets the cap at each replay; 0 or less
    lifts it (a run-only sweep), a value that is no number keeps the default."""
    from collections import Counter

    from aiter.aot.flydsl import aot_warm_up, call_warm_up
    from aiter.aot.flydsl.call_signature import CallSignature

    monkeypatch.setattr(call_warm_up, "_MAX_REPLAYS", 2)
    monkeypatch.setattr(call_warm_up, "_replays_started", Counter())
    monkeypatch.setattr(call_warm_up, "_logged", set())
    monkeypatch.setenv(call_warm_up.MAX_REPLAYS_ENV, value)
    monkeypatch.setattr(call_warm_up, "_pending", lambda sig: ("s", "gfx950", 256))
    monkeypatch.setattr(call_warm_up, "_replay", lambda *a: aot_warm_up.WARMED_UP)
    outcomes = [
        call_warm_up._warm_up(CallSignature("e", "m", (("k", i),), 8, (), 16))[0]
        for i in range(4)
    ]
    assert outcomes.count(aot_warm_up.WARMED_UP) == replayed


def test_a_dead_naming_worker_fails_each_m_of_its_batch(monkeypatch):
    """No retry one M per worker: the M are listed in the error."""
    from aiter.aot.flydsl import call_replay

    monkeypatch.setattr(call_replay, "get_max_workers", lambda n, method: 1)
    monkeypatch.setattr(
        call_replay, "run_jobs_parallel", lambda fn, jobs: [{} for _ in jobs]
    )
    named = call_replay._name_points([1, 2])
    assert sorted(named) == [1, 2]
    assert all(r["fatal"] and "M=[1, 2]" in r["error"] for r in named.values())


def test_a_replay_s_job_count_is_capped_like_its_default(monkeypatch):
    """The replay slots of a host are counted with _MAX_WORKERS each."""
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.delenv("AITER_MAX_JOBS", raising=False)
    monkeypatch.setenv(aot_warm_up._JOBS_ENV, "1000")
    assert aot_warm_up._workers() == aot_warm_up._MAX_WORKERS
    monkeypatch.setenv(aot_warm_up._JOBS_ENV, "3")
    assert aot_warm_up._workers() == 3


@pytest.mark.parametrize(
    "capture,moe,expected", [(True, True, 0), (False, True, 1), (False, False, 0)]
)
def test_moe_warms_before_dispatch_even_on_memory_hits(
    monkeypatch, warming, entry_name, capture, moe, expected
):
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(wu, "_device_info", lambda *a: (("arch", "gfx950"),))

    @wu.replayed_entry(
        entry_name, tokens=("x",), **(wu.MOE_REPLAY if moe else wu.GEMM_REPLAY)
    )
    def call(x):
        assert len(warming) == expected  # no launch, trace or cache lookup

    call(torch.empty(32, 16))
    assert len(warming) == expected


def test_non_power_of_two_serving_limit_is_replayed():
    from aiter.aot.flydsl.call_replay import token_points

    assert 6153 in token_points(32, 6153)


def test_preload_is_local_does_not_dispatch_and_keeps_jit_handles(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from aiter.ops.flydsl.kernels import tensor_shim as ts

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    trace, launched = [], []

    def build(exe, *args):
        trace.append(args)
        return lambda *a: launched.append(a)

    monkeypatch.setattr(ts, "_compile_only", build)

    def fn():
        pass

    with ts.preload_launches():
        for key in (16, 64, 16):
            ts._run_compiled(fn, 0, key, specialization_key=key)
        with pytest.raises(TypeError):
            ts._run_compiled(fn, torch.empty(1))
        assert launched == []
        with ThreadPoolExecutor(1) as pool:
            pool.submit(ts._run_compiled, fn, 3, 64, specialization_key=64).result()
    ts._run_compiled(fn, 7, 16, specialization_key=16)
    assert trace == [(0, 16), (0, 64)]
    assert launched == [(3, 64), (7, 16)]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    with ts.preload_launches():
        ts._run_compiled(fn, 0, 16, specialization_key=16)
    assert len(trace) == 3


def test_grouped_replay_sees_both_sides_of_a_non_power_of_two_quant_threshold(
    monkeypatch,
):
    from aiter.aot.flydsl.call_replay import token_points
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_token_edges

    monkeypatch.setenv("AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS", "3501")
    points = token_points(32, 8192, extra_edges=grouped_token_edges(6))
    assert {3500, 3501, 3502} <= set(points)


def test_tp_arms_one_count_per_configuration_including_a_single_prefill_row(
    monkeypatch,
):
    import types

    from aiter.ops.flydsl.kernels.mega_moe_tp import mega_moe_tp as tp
    from aiter.ops.flydsl.kernels.mega_moe_tp.mega_moe_tp import (
        LaunchCfg,
        MegaMoeTPEngine,
    )

    engine = object.__new__(MegaMoeTPEngine)
    engine.mmax = 8192
    engine._warm_counts = range(1, 4097)

    def config(m):
        assert m <= 4096
        if m == 3501:
            raise ValueError("outside this schedule")
        return LaunchCfg(5 if m == 3502 else 3)

    engine.config = config
    engine.tail_ok = lambda m: m <= 32
    engine.tail_config = engine.config
    armed = []
    engine._compile = lambda cfg, m: armed.append((cfg.mt, cfg.tn, m))
    engine._key = lambda cfg: cfg
    engine._armed = set()
    engine.device, engine.tp = "cpu", 1
    engine.arena = types.SimpleNamespace(group=None)
    monkeypatch.setattr(tp.torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(
        tp.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(0, obj),
    )
    engine._arm_all(True, True)
    assert armed == [(3, 0, 1), (3, 1, 1), (3, 2, 1), (5, 0, 3502)]
    assert len(engine._armed) == 4


def test_moe_replays_single_token_top1_and_router_edges():
    import torch

    from aiter.aot.flydsl import call_signature as cs
    from aiter.aot.flydsl import call_warm_up as wu
    from aiter.aot.flydsl import moe
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_token_edges

    entry = wu.Entry(
        "moe",
        "m",
        "f",
        tokens=("hidden_states", "topk_ids", "topk_weight"),
        **wu.MOE_REPLAY,
    )
    hidden = torch.empty(1, 6144)
    sig = cs.capture(
        "moe",
        entry,
        {
            "hidden_states": hidden,
            "topk_ids": torch.empty(1, 1, dtype=torch.int32),
            "topk_weight": torch.empty(1, 1),
        },
        (),
        32768,
    )
    assert dict(sig.args)["topk_ids"].token_dim == 0
    assert moe.call_edges(sig, "gfx1250", 192) == grouped_token_edges(1, 6144, 192)
    router = cs.capture(
        "moe",
        entry,
        {"hidden_states": hidden, "topk": 5, "num_fused_shared_experts": 1},
        (),
        32768,
    )
    edges = moe.call_edges(router, "gfx1250-strict", 192)
    assert edges == grouped_token_edges(5, 6144, 192) | grouped_token_edges(
        6, 6144, 192
    )
    assert 86 in edges
    assert not moe.call_edges(router, "gfx950", 256)


def test_moe_instance_warms_before_init_and_retries_after_capture(
    monkeypatch, warming, entry_name
):
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    capturing = True
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    counts = []

    @wu.replayed_instance(entry_name, warm_on_entry=True)
    class Model:
        def __init__(self, width):
            counts.append(len(warming))

        def forward(self):
            counts.append(len(warming))

    model = Model(64)
    capturing = False
    model.forward()
    model.forward()
    Model(128)
    assert counts == [0, 1, 1, 2]


@pytest.mark.parametrize("missing", ["json", "o", "truncated"])
def test_moe_stamp_requires_each_artifact(tmp_path, missing):
    import json

    from aiter.aot.flydsl import aot_warm_up as aw

    stamp = tmp_path / "warm_up" / "call-moe.done"
    stamp.parent.mkdir()
    stem = tmp_path / "grouped" / "digest-ir"
    stem.parent.mkdir()
    deps = {"artifacts": ["grouped/digest-ir"]}
    stamp.with_suffix(".a.done").write_text(json.dumps({"deps": deps}))
    if missing != "json":
        stem.with_suffix(".json").write_text("{}")
    if missing != "o":
        stem.with_suffix(".o").write_bytes(
            b"bad" if missing == "truncated" else b"\x7fELF"
        )
    assert aw._stamped(stamp) is None
    stem.with_suffix(".json").write_text("{}")
    stem.with_suffix(".o").write_bytes(b"\x7fELF")
    assert aw._stamped(stamp) == aw.ALREADY_WARMED_UP


def test_moe_replays_tables_discovered_only_during_bisection(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from aiter.aot.flydsl import call_replay as cr

    csv = tmp_path / "new.csv"
    csv.write_text("token\n3501\n")
    reads = {}
    seen = set()

    def point(m):
        seen.add(m)
        return {"m": m, "entries": [], "kernels": []}

    def bisect(named):
        reads[("table",)] = str(csv)
        return True

    monkeypatch.setattr(cr, "_READS", reads)
    monkeypatch.setattr(cr, "_note_deps", lambda: None)
    monkeypatch.setattr(cr, "_replay_point", point)
    monkeypatch.setattr(cr, "_name_points", lambda ms: {m: point(m) for m in ms})
    monkeypatch.setattr(cr, "_bisect_points", bisect)
    monkeypatch.setattr(cr, "run_jobs_parallel", lambda *a: [])
    assert cr._replay(
        SimpleNamespace(m=1, args=(), max_m=4096),
        SimpleNamespace(kind="call", edges=None, tiles=False),
    )
    assert {3500, 3501, 3502} <= seen


def test_an_in_process_warm_up_settles_once(monkeypatch, warming):
    """Like a signature's: built once, a failure is not retried (its launches
    build what they miss), COMPILE_ONLY and graph capture ask again."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    capturing = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    built = []
    settled = {}

    def build():
        built.append(wu._local.busy)  # its trace is not a launch

    assert wu.warm_up_locally(settled, "k", "x", build) is None
    capturing = False
    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert wu.warm_up_locally(settled, "k", "x", build) is None
    monkeypatch.delenv("COMPILE_ONLY")
    state = wu.warm_up_locally(settled, "k", "x", build)
    assert type(state) is wu.Local and state.describe() == "x (in process)"
    assert wu.warm_up_locally(settled, "k", "x", build) is state
    assert built == [True] and not wu._local.busy

    def broken():
        built.append("broken")
        raise RuntimeError("no")

    assert wu.warm_up_locally(settled, "b", "y", broken) is wu._FAILED
    assert wu.warm_up_locally(settled, "b", "y", broken) is wu._FAILED
    assert built.count("broken") == 1
    monkeypatch.setattr(wu, "_ACTIVE", False)
    assert wu.warm_up_locally({}, "k", "x", build) is None


@pytest.mark.parametrize("failed", [False, True])
def test_a_build_inside_a_local_frame_is_seen(monkeypatch, failed):
    from aiter.aot.flydsl import call_warm_up as wu

    state = wu._FAILED if failed else wu.Local("mega")
    monkeypatch.setattr(wu, "_logged", set())
    with wu.local_frame(None):
        assert wu._local.call is None
    monkeypatch.setenv(wu.STRICT_ENV, "1")
    with (
        wu.local_frame(state),
        pytest.raises(wu.StrictCompileError, match="failed" if failed else "mega"),
    ):
        wu.check_launch("kernel", "trace")
    assert wu._local.call is None
    monkeypatch.delenv(wu.STRICT_ENV)
    with wu.local_frame(state):
        wu.check_launch("kernel", "trace")  # logged (unless failed), no raise


def test_an_entry_inside_a_local_frame_does_not_warm_on_entry(
    monkeypatch, warming, entry_name
):
    """Its launches are the in-process warm-up's: no signature is
    identified at each call."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x):
        return wu._local.call

    x = torch.empty(4, 8)
    with wu.local_frame(wu.Local("mega")):
        frame = op(x)
    assert not warming and frame[0][4].what == "mega"
    op(x)
    assert len(warming) == 1


@pytest.fixture
def counting_capture(monkeypatch):
    """The calls of capture() made by entry calls."""
    from aiter.aot.flydsl import call_warm_up as wu

    made = []
    real = wu.capture

    def capture(*args, **kwargs):
        made.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(wu, "capture", capture)
    return made


def test_a_warm_on_entry_call_captures_its_signature_once_per_key(
    monkeypatch, warming, entry_name, counting_capture
):
    """New tensors of the same shapes are recognised without capture() (some
    100-200 us a call); what the signature settled to is still read each call."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x, w, scale=1.0, flag=False):
        return wu._local.call[4]

    w = torch.empty(8, 16)
    w.is_shuffled = True
    first = op(torch.empty(4, 16), w)
    again = op(torch.empty(4, 16), torch.empty(8, 16).requires_grad_(False), 1.0)
    assert len(counting_capture) == 2  # w without its attribute; scale passed
    for _ in range(3):
        assert op(torch.empty(4, 16), w) is first
    assert len(counting_capture) == 2 and len(warming) == 2
    assert again is not first
    # A settled state forgotten (a new process's view) is settled again.
    wu._settled.clear()
    assert op(torch.empty(4, 16), w) is first
    assert len(counting_capture) == 2 and len(warming) == 3


@pytest.mark.parametrize(
    "change",
    ["dtype", "strides", "alignment", "negative_zero", "int_flag", "attr", "m"],
)
def test_calls_of_distinct_signatures_never_share_a_key(
    monkeypatch, warming, entry_name, counting_capture, change
):
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x, w, scale=0.0, flag=False):
        return wu._local.call[4]

    def weight():
        w = torch.empty(16, 16)
        w.is_shuffled = True
        return w

    first = op(x=torch.empty(4, 17), w=weight(), scale=0.0, flag=False)
    call = {"x": torch.empty(4, 17), "w": weight(), "scale": 0.0, "flag": False}
    if change == "dtype":
        call["x"] = call["x"].half()
    elif change == "strides":
        call["w"] = weight().t()
        call["w"].is_shuffled = True
    elif change == "alignment":
        call["x"] = torch.empty(4 * 17 + 1)[1:].view(4, 17)
    elif change == "negative_zero":
        call["scale"] = -0.0
    elif change == "int_flag":
        call["flag"] = 0
    elif change == "attr":
        call["w"].is_shuffled = 1
    else:
        call["x"] = torch.empty(5, 17)
    second = op(**call)
    assert len(counting_capture) == 2
    if change == "m":
        assert second.digest() == first.digest()  # M is not in the signature
    else:
        assert second.digest() != first.digest()


def test_a_call_no_replay_can_remake_is_known_by_its_key(
    monkeypatch, warming, entry_name, counting_capture
):
    """An idle rank's M=0 call is not captured again at every step; an
    argument with no key (a dict) is captured at every call, as before."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x, extra=None):
        return wu._local.call[4]

    for _ in range(3):
        assert op(torch.empty(0, 8)) is wu._NOT_WARMED_UP
    assert len(counting_capture) == 1 and not warming
    for _ in range(2):
        op(torch.empty(4, 8), {"a": 1})
    assert len(counting_capture) == 3 and len(warming) == 1


def test_a_warm_on_entry_call_under_graph_capture_settles_nothing(
    monkeypatch, warming, entry_name, counting_capture
):
    """Even a key already known leaves the frame unsettled while capturing."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    capturing = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: bool(capturing)
    )

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x):
        return wu._local.call[4]

    assert op(torch.empty(4, 8)) is not None
    capturing.append(True)
    assert op(torch.empty(4, 8)) is None
    assert len(counting_capture) == 1


def test_moe_entries_settle_on_entry_only_on_gfx950_and_gfx1250():
    from aiter.aot.flydsl import call_warm_up as wu

    assert wu.MOE_REPLAY["warm_on_entry"]
    assert wu.MOE_REPLAY["entry_archs"] == ("gfx950", "gfx1250")


@pytest.mark.parametrize(
    "arch, on_entry",
    [("gfx950", True), ("gfx1250", True), ("gfx942", False), (None, False)],
)
def test_warm_on_entry_follows_the_entry_archs(
    monkeypatch, warming, entry_name, counting_capture, arch, on_entry
):
    """Elsewhere an entry call captures nothing and settles nothing on entry:
    its first miss settles it, as before warm_on_entry (main's behaviour)."""
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    info = (("arch", arch), ("cu_num", 256)) if arch else ()
    looked = []
    monkeypatch.setattr(wu, "_device_info", lambda *a: looked.append(1) or info)

    @wu.replayed_entry(
        entry_name,
        tokens=("x",),
        warm_on_entry=True,
        entry_archs=("gfx950", "gfx1250"),
    )
    def op(x):
        return wu._local.call[4]

    for _ in range(3):
        state = op(torch.empty(4, 16))
    assert wu._on_entry_by[entry_name] is on_entry  # resolved once per entry
    if on_entry:
        assert len(counting_capture) == 1 and len(warming) == 1
        assert state is not None
    else:
        assert len(looked) == 1 and counting_capture == [] and warming == []
        assert state is None  # left for warm_up_launch() at a miss


def test_warm_on_entry_without_entry_archs_applies_everywhere(
    monkeypatch, warming, entry_name, counting_capture
):
    import torch

    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(wu, "_device_info", lambda *a: (("arch", "gfx942"),))

    @wu.replayed_entry(entry_name, tokens=("x",), warm_on_entry=True)
    def op(x):
        return wu._local.call[4]

    op(torch.empty(4, 16))
    assert len(counting_capture) == 1 and len(warming) == 1


def test_a_failed_optional_preload_is_logged_once_and_left_to_first_use(
    monkeypatch, caplog
):
    from aiter.aot.flydsl import call_warm_up as wu

    monkeypatch.delenv(wu.STRICT_ENV, raising=False)
    monkeypatch.setattr(wu, "_logged", set())
    ran = []

    def boom():
        ran.append(1)
        raise ValueError("no such tile")

    assert wu.try_preload("a test launcher", boom) is False
    assert wu.try_preload("a test launcher", boom) is False
    assert len(ran) == 2
    assert wu.try_preload("a fine launcher", ran.append, 2) is True
    assert ran[-1] == 2
    assert (("preload", "a test launcher")) in wu._logged
    monkeypatch.setenv(wu.STRICT_ENV, "1")
    with pytest.raises(ValueError, match="no such tile"):
        wu.try_preload("a test launcher", boom)
