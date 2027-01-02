"""FlyDSL AOT replay: how it hooks into FlyDSL's launches, which errors at a
size inside a row's range it may report as the runtime refusing that size, and
the command line its per-arch processes get.

These run on CPU: each launch happens inside ``dry_run`` and compiles nothing.
"""

import contextlib
import csv
import functools
import importlib
import itertools
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.jit_function import JitFunction

from aiter.aot.flydsl import replay
from aiter.aot.flydsl.dry_run import dry_run

_JOB = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64}


@pytest.fixture
def run_only(tmp_path, monkeypatch):
    """An empty cache that every launch must hit: a real launch derives its
    key, then fails on the miss."""
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_RUN_ONLY", "1")


def _launcher():
    # A JitFunction binds its cache directory on its first launch.
    @flyc.jit
    def launch(a: fx.Tensor, n: fx.Constexpr[int]):
        pass

    return launch


def _module(replay_job, refusals=()):
    return SimpleNamespace(
        replay=replay_job, describe=lambda job: f"M={job['m']}", REFUSALS=refusals
    )


def _keyless(self, args, kwargs, **_options):
    """A FlyDSL launch that no longer derives its key in _build_full_cache_key."""


def test_identified_kernels_are_the_keys_launches_look_up(run_only):
    launch = _launcher()
    with dry_run("gfx950", 256):
        a = torch.empty(8, device="cuda")
        with (
            replay.requested_kernels() as looked_up,
            pytest.raises(RuntimeError, match="no usable AOT cache"),
        ):
            launch(a, 1)
        with replay.identified_kernels() as identified:
            assert launch(a, 1) is None
    assert len(looked_up) == 1
    assert identified == looked_up


def test_a_launch_that_derives_no_key_fails_the_replay(run_only):
    launch = _launcher()
    module = _module(lambda job: launch(torch.empty(8, device="cuda"), job["m"]))
    with mock.patch.object(JitFunction, "_compile_or_execute", _keyless):
        with pytest.raises(replay.ReplayHookBroken):
            replay._kernel_sets(module, _JOB, range(1, 4))
        result, kernels = replay.replay_job(module, _JOB, probe=True)
    assert result["compile_time"] is None
    assert kernels is None


def test_a_probe_error_is_a_refusal_only_where_the_module_declares_it():
    def refuse(job):
        raise RuntimeError(f"no config for M={job['m']}")

    declared = _module(refuse, refusals=(r"^RuntimeError: no config for M=",))
    result, kernels = replay.replay_job(declared, _JOB, probe=True)
    assert result["refused"] == "RuntimeError: no config for M=64"
    assert kernels == frozenset()

    for module, probe in ((declared, False), (_module(refuse), True)):
        result, kernels = replay.replay_job(module, _JOB, probe=probe)
        assert result["compile_time"] is None
        assert kernels is None


def test_an_export_failure_host_code_caught_still_fails_the_job():
    """aot_cache records it before it raises: a try/except of the op's own
    (a fallback path) must not hide it from the warm-up's replay."""
    from aiter.aot.flydsl import aot_cache

    def swallow(job):
        aot_cache.export_failures.append("a_cache ('k',): export failed")
        try:
            raise RuntimeError("export failed")
        except RuntimeError:
            pass  # the op's fallback

    result, kernels = replay.replay_job(_module(swallow), _JOB)
    assert result["compile_time"] is None and kernels is None
    result, kernels = replay.replay_job(_module(lambda job: None), _JOB)
    assert result["compile_time"] is not None  # cleared for the next job


def test_the_dry_run_answers_a_launch_s_raw_stream_query(monkeypatch):
    from aiter.ops.flydsl.kernels import tensor_shim

    def no_gpu(_index):
        raise RuntimeError("HIP error: no ROCm-capable device is detected")

    monkeypatch.setattr(tensor_shim, "_get_current_raw_stream", no_gpu)
    with dry_run("gfx950", 256):
        assert isinstance(tensor_shim.current_stream_arg(), fx.Stream)


def test_the_dry_run_answers_a_launch_s_current_device_query(monkeypatch):
    from aiter.ops.flydsl.kernels import tensor_shim

    def no_gpu():
        raise RuntimeError("HIP error: no ROCm-capable device is detected")

    monkeypatch.setattr(torch._C, "_cuda_getDevice", no_gpu)
    assert tensor_shim._current_device() is None
    with dry_run("gfx950", 256):
        assert tensor_shim._current_device() == 0


def test_the_dry_run_never_asks_hip_whether_cuda_is_available(monkeypatch):
    """FakeTensorMode asks ``torch.cuda.is_available()`` as it is entered, as it
    moves a tensor to a device and as it makes its first CUDA tensor; HIP's
    answer opens the driver."""

    def no_hip():
        raise RuntimeError("HIP reached: hipGetDeviceCount")

    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", no_hip)
    with dry_run("gfx950", 256):
        assert torch.cuda.is_available() is False
        moved = torch.tensor([1, 2]).to("cuda:0")
        built = torch.tensor([1, 2], device="cuda:0")
    assert moved.device.type == built.device.type == "cuda"


def test_a_replay_batch_holds_one_cu_count(monkeypatch):
    monkeypatch.setattr(replay, "_JOBS_PER_WORKER", 4)
    jobs = [
        {"n": n, "k": 4096, "m": m, "cu_num": cu}
        for n in (64, 128)
        for m in (1, 2, 3)
        for cu in (128, 256)
    ]
    batches = replay._batches(jobs)
    assert all(len({job["cu_num"] for job in batch}) == 1 for batch in batches)
    assert sorted(map(repr, itertools.chain(*batches))) == sorted(map(repr, jobs))


def test_the_dry_run_builds_capture_scoped_scratch_without_asking_hip(monkeypatch):
    """A split-K GEMM's cached semaphores ask HIP which capture the stream is in;
    with the GPUs hidden that fails, and a replay never captures."""
    from aiter.utility import graph_alloc

    def no_gpu(_stream):
        raise RuntimeError("hipStreamGetCaptureInfo failed with error 100")

    monkeypatch.setattr(graph_alloc, "_capture_id", no_gpu)
    calls = []

    @graph_alloc.capture_scoped_cache
    def zeros(device):
        calls.append(device)
        return torch.zeros(4, dtype=torch.int32, device=device)

    with dry_run("gfx950", 256):
        device = torch.device("cuda", 0)
        assert zeros(device) is zeros(device)
    assert calls == [device]


def test_the_dry_run_pads_an_mxfp4_scale_with_the_gpus_hidden():
    """``shuffle_scale_a16w4`` pads a scale whose K/32 is not a multiple of 8
    with ``padded[:, :k] = scale``. On torch 2.9.1 the bindings of
    ``__setitem__`` and ``copy_`` take a device guard, which with the GPUs
    hidden, as a replay process hides them, raises hipErrorNoDevice."""
    from aiter.aot.flydsl.common import replay_env

    code = (
        "import torch\n"
        "from aiter import dtypes\n"
        "from aiter.aot.flydsl.dry_run import dry_run\n"
        "from aiter.ops.shuffle import shuffle_scale_a16w4\n"
        "with dry_run('gfx950', 256):\n"
        "    scale = torch.empty(2 * 3584, 12, dtype=dtypes.fp8_e8m0, device='cuda')\n"
        "    assert shuffle_scale_a16w4(scale, 2, False).shape == (2 * 3584, 16)\n"
        "    scale[0] = 1.0\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=replay_env("gfx950"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def test_the_dry_run_answers_an_assignment_through_an_index(monkeypatch):
    """torch 2.9.1's guarded ``__setitem__`` binding, simulated so that a torch
    without the guard runs the stand-in too. The scale shuffles' K padding, the
    int4 weight packing and MegaMoE's peer pointer table assign this way."""

    def no_gpu(*_args):
        raise RuntimeError("HIP error: no ROCm-capable device is detected")

    monkeypatch.setattr(torch.Tensor, "__setitem__", no_gpu)
    with dry_run("gfx950", 256):
        scale = torch.empty((4, 16), device="cuda", dtype=torch.uint8)
        scale[:, :12] = torch.empty((4, 12), device="cuda", dtype=torch.uint8)
        scale[:, 0] = scale[:, 1] | (scale[:, 2] << 4)
        table = torch.empty(8, device="cuda", dtype=torch.int64)
        table[3] = 1 << 40
        assert scale.shape == (4, 16)
        assert table.shape == (8,)


def test_the_dry_run_gives_each_storage_its_own_address_range():
    """Host code compares pointers and the byte ranges they span, so fake
    storages must be disjoint, aligned allocations, as on a GPU."""
    with dry_run("gfx1250", 256):
        tensors = [
            torch.empty(shape, dtype=dtype, device="cuda")
            for shape, dtype in (
                ((1, 4096), torch.bfloat16),
                ((128, 4096), torch.bfloat16),
                ((1, 128), torch.bfloat16),
                ((3,), torch.uint8),
                ((8, 4096), torch.float32),
            )
        ]
        spans = [
            (t.data_ptr(), t.data_ptr() + t.untyped_storage().nbytes()) for t in tensors
        ]
    assert all(start % 4096 == 0 for start, _ in spans)
    for (start_a, end_a), (start_b, end_b) in itertools.combinations(spans, 2):
        assert end_a <= start_b or end_b <= start_a


def test_a_view_keeps_its_storage_s_address_under_the_dry_run():
    with dry_run("gfx1250", 256):
        base = torch.empty((8, 128), dtype=torch.bfloat16, device="cuda")
        assert base.data_ptr() == base.data_ptr()
        assert base[2:].data_ptr() == base.data_ptr() + 2 * 128 * 2
        assert base[:, 64:].data_ptr() == base.data_ptr() + 64 * 2
        assert base.t().data_ptr() == base.data_ptr()
        assert torch.empty(0, device="cuda").data_ptr() == 0


@pytest.mark.parametrize(
    ("m", "block_k", "stages"), [(1, 128, 5), (2, 256, 3), (4, 512, 2), (8, 512, 2)]
)
def test_a_split_k_tdm_gemm_replay_reaches_flydsl(m, block_k, stages):
    """The gfx1250 TDM GEMM refuses an output that overlaps its inputs. The
    fresh output of a replay must pass that check, as on a GPU (#8134: the
    split-K bf16_tuned_gemm rows of Qwen3.5-397B, N=128 K=4096)."""
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

    with dry_run("gfx1250", 256):
        a = torch.empty((m, 4096), dtype=torch.bfloat16, device="cuda")
        b = torch.empty((128, 4096), dtype=torch.bfloat16, device="cuda")
        with replay.identified_kernels() as kernels:
            gemm_a16w16_tdm(
                a,
                b.t(),
                block_m=16,
                block_n=16,
                block_k=block_k,
                stages=stages,
                m_waves=1,
                n_waves=1,
                split_k=8,
            )
    assert len(kernels) == 1


def test_per_arch_replays_get_the_command_line(monkeypatch):
    argv = ["--shape", "12:12:192:128", "--check"]
    forwarded = []

    def run(module_name, jobs, argv, env=None):
        forwarded.append(argv)
        return 0

    monkeypatch.setattr(sys, "argv", ["fmha_fp8", *argv])
    monkeypatch.setattr(replay, "run", run)
    # main() sets FLYDSL_RUNTIME_RUN_ONLY for --check.
    with mock.patch.dict(os.environ), pytest.raises(SystemExit) as exited:
        replay.main("aiter.aot.flydsl.fmha_fp8", "FP8 FMHA AOT")
    assert exited.value.code == 0
    assert forwarded == [argv]


def test_a4w4_csv_rows_reach_flydsl_through_public_replay(monkeypatch):
    from aiter.aot.flydsl import gemm
    from aiter.ops.gemm_op_a4w4 import get_GEMM_config

    path = (
        _REPO_ROOT
        / "aiter/configs/model_configs/narrow_n_a4w4_blockscale_tuned_gemm.csv"
    )
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = {
        (int(row["M"]), int(row["N"]), int(row["K"]), row["kernelName"])
        for row in rows
        if row["kernelName"].startswith("flydsl_")
    }
    jobs = gemm.parse_csv(str(path))
    assert len(jobs) == len(expected) == 21
    assert {(j["m"], j["n"], j["k"], j["kernel_name"]) for j in jobs} == expected

    monkeypatch.setenv("AITER_CONFIG_GEMM_A4W4", str(path))
    monkeypatch.delattr(get_GEMM_config, "gemm_dict", raising=False)
    monkeypatch.delattr(get_GEMM_config, "has_gfx", raising=False)
    get_GEMM_config.cache_clear()
    try:
        with dry_run("gfx950", 256, python_ops=True):
            for job in jobs:
                with replay.identified_kernels() as kernels:
                    gemm.replay(job)
                assert kernels, job
    finally:
        get_GEMM_config.cache_clear()


def _blocked_jobs():
    from aiter.aot.flydsl import chunk_gdn_blocked
    from aiter.aot.flydsl.common import collect_aot_jobs

    # The XCD/CU variants come from XCD_VARIANTS through replay's fork.
    return replay._with_xcd_variants(
        chunk_gdn_blocked,
        collect_aot_jobs(chunk_gdn_blocked.DEFAULT_CSVS, chunk_gdn_blocked.parse_csv),
    )


def _blocked_job(**overrides):

    job = next(
        j
        for j in _blocked_jobs()
        if j["use_h0"] and not j["state_bf16"] and j["num_xcds"] == 8
    )
    return {**job, **overrides}


def _replayed_kernels(module, job, monkeypatch):
    # A kernel's closure constants (NUM_XCDS) enter its identity through the
    # cache manager key, which FlyDSL derives only with its cache enabled.
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    with (
        dry_run("gfx950", job["cu_num"], python_ops=True, num_xcds=job.get("num_xcds")),
        replay.identified_kernels() as kernels,
    ):
        module.replay(job)
    return kernels


def test_xcd_counts_are_distinct_kernels_and_jobs(monkeypatch):
    from aiter.aot.flydsl import chunk_gdn_blocked

    four = _replayed_kernels(chunk_gdn_blocked, _blocked_job(num_xcds=4), monkeypatch)
    eight = _replayed_kernels(chunk_gdn_blocked, _blocked_job(num_xcds=8), monkeypatch)
    assert len(four) == len(eight) == 3
    assert not four & eight
    jobs = _blocked_jobs()
    assert {(j["num_xcds"], j["cu_num"]) for j in jobs} == {(4, 128), (8, 256)}
    assert len({tuple(sorted(j.items())) for j in jobs}) == len(jobs)
    assert chunk_gdn_blocked.describe(jobs[0]) != chunk_gdn_blocked.describe(
        {**jobs[0], "num_xcds": 12 - jobs[0]["num_xcds"]}
    )


def _gdn_h_row_jobs():
    from aiter.aot.flydsl import chunk_gdn_h
    from aiter.aot.flydsl.common import collect_aot_jobs

    return chunk_gdn_h, collect_aot_jobs(
        chunk_gdn_h.DEFAULT_CSVS, chunk_gdn_h.parse_csv
    )


def test_gdn_h_rows_fork_to_the_part_they_were_tuned_on():
    module, rows = _gdn_h_row_jobs()
    forked = replay._with_xcd_variants(module, rows)
    assert rows and len(forked) == len(rows)
    assert {(j["num_xcds"], j["cu_num"]) for j in forked} == {(4, 80)}


def test_gdn_h_row_parts_are_in_the_device_table():
    _, rows = _gdn_h_row_jobs()
    for gfx, cu_num in {(j["gfx"], j["cu_num"]) for j in rows}:
        assert cu_num in {cus for _, cus in replay.DEVICE_PARTS[gfx]}, (gfx, cu_num)


def test_device_parts_match_build_target_cu_counts():
    from aiter.jit.utils.build_targets import GFX_CU_NUMS_MAP

    for gfx, parts in replay.DEVICE_PARTS.items():
        assert tuple(cus for _, cus in parts) == GFX_CU_NUMS_MAP[gfx]


def test_unknown_cu_num_raises():
    module, rows = _gdn_h_row_jobs()
    with pytest.raises(ValueError, match="cu_num=77"):
        replay._with_xcd_variants(module, [{**rows[0], "cu_num": 77}])


def test_entry_identifier_forwards_num_xcds_without_hip_query(monkeypatch):
    import contextlib
    import types

    from aiter.aot.flydsl import dry_run as dry_run_mod
    from aiter.jit.utils import chip_info

    def no_query(*_a, **_k):
        raise AssertionError("live HIP XCD query during entry identification")

    seen = {}

    @contextlib.contextmanager
    def fake_dry_run(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        yield

    monkeypatch.setattr(chip_info, "_query_num_xccs", no_query)
    monkeypatch.setattr(chip_info, "get_current_hip_device", no_query)
    monkeypatch.setattr(dry_run_mod, "dry_run", fake_dry_run)
    module = types.SimpleNamespace(replay=lambda job: None)
    job = {"gfx": "gfx950", "cu_num": 128, "num_xcds": 4}
    with replay._entry_identifier(module, job) as identify:
        assert identify(1) == frozenset()
    assert seen["kwargs"]["num_xcds"] == 4
    assert seen["args"][1] == 128


def test_replay_does_not_query_hip_for_the_xcd_count(monkeypatch):
    from aiter.aot.flydsl import chunk_gdn_blocked
    from aiter.jit.utils import chip_info

    def no_query(*_a, **_k):
        raise AssertionError("live HIP XCD query during replay")

    monkeypatch.setattr(chip_info, "_query_num_xccs", no_query)
    monkeypatch.setattr(chip_info, "get_current_hip_device", no_query)
    assert len(_replayed_kernels(chunk_gdn_blocked, _blocked_job(), monkeypatch)) == 3


@pytest.mark.parametrize("is_varlen", [False, True])
def test_blocked_gate_reads_no_device_lengths(monkeypatch, is_varlen):
    """Dense input is one sequence of T tokens and varlen carries host lengths;
    neither may copy cu_seqlens back from the device."""
    from aiter.aot.flydsl import chunk_gdn_blocked

    def read_back(*_a, **_k):
        raise AssertionError("device-to-host read")

    monkeypatch.setattr(torch.Tensor, "tolist", read_back)
    monkeypatch.setattr(torch.Tensor, "item", read_back)
    kernels = _replayed_kernels(
        chunk_gdn_blocked, _blocked_job(is_varlen=is_varlen), monkeypatch
    )
    assert len(kernels) == 3


def test_a_one_chunk_rule_job_stays_on_the_serial_path(monkeypatch):
    from aiter.aot.flydsl import chunk_gdn_h

    job = {**_blocked_job(), "kernel_name": "chunk_gdn_fwd_h_flydsl_opt", "m": 8192}
    del job["total_chunks"], job["max_seq_chunks"]
    assert len(_replayed_kernels(chunk_gdn_h, job, monkeypatch)) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_out", [False, True])
def test_mm_fallback_with_fp32_output_under_dry_run(dtype, with_out):
    # The smallest M probed for kimik3_bf16_tuned_gemm has no tuned config
    # and reaches torch.mm with out_dtype, whose torch 2.9.1 meta is broken.
    with dry_run("gfx950", 256):
        a = torch.empty((1, 7168), device="cuda", dtype=dtype)
        w = torch.empty((896, 7168), device="cuda", dtype=dtype)
        out = torch.empty((1, 896), device="cuda", dtype=torch.float32)
        result = torch.mm(
            a, w.t(), out_dtype=torch.float32, **({"out": out} if with_out else {})
        )
        assert result.shape == (1, 896)
        assert result.dtype == torch.float32
        assert result.device == a.device
        if with_out:
            assert result is out


def test_mm_fallback_still_checks_shape_and_output_dtype():
    with dry_run("gfx950", 256):
        a = torch.empty((1, 16), device="cuda", dtype=torch.bfloat16)
        w = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="same reduction dim"):
            torch.mm(a, w, out_dtype=torch.float32)
        with pytest.raises(RuntimeError, match="out_dtype"):
            torch.mm(a, w.t(), out_dtype=torch.float64)


@pytest.mark.parametrize("raise_in_body", [False, True])
def test_legacy_mm_meta_is_restored_after_dry_run(raise_in_body):
    import inspect

    from torch._meta_registrations import meta_mm
    from torch._subclasses.fake_tensor import FakeTensorMode

    if (
        not hasattr(torch.ops.aten.mm, "dtype")
        or "out_dtype" in inspect.signature(meta_mm).parameters
    ):
        pytest.skip("torch already has out_dtype meta support")

    def mm():
        a = torch.empty((1, 16), device="cuda", dtype=torch.bfloat16)
        w = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
        return torch.mm(a, w.t(), out_dtype=torch.float32)

    with FakeTensorMode(), pytest.raises(TypeError, match="meta_mm"):
        mm()
    from contextlib import nullcontext

    expected = (
        pytest.raises(RuntimeError, match="end replay")
        if raise_in_body
        else nullcontext()
    )
    with expected, dry_run("gfx950", 256):
        assert mm().dtype == torch.float32
        if raise_in_body:
            raise RuntimeError("end replay")
    with FakeTensorMode(), pytest.raises(TypeError, match="meta_mm"):
        mm()


@pytest.mark.parametrize("with_out", [False, True])
def test_mm_dtype_backport_runs_against_a_simulated_legacy_meta(monkeypatch, with_out):
    # On a torch whose meta_mm takes out_dtype (CI's), the backport would never
    # run. Simulate torch 2.9.1's two-argument meta_mm and its failure, so the
    # backport is exercised, and restored, on every torch.
    import torch._meta_registrations as meta_registrations
    from torch._subclasses import fake_impls
    from torch._subclasses.fake_tensor import FakeTensorMode

    def meta_mm(a, b):
        raise TypeError("meta_mm() takes 2 positional arguments but 3 were given")

    def legacy(fake_mode, func, *args, **kwargs):
        return meta_mm(*args, **kwargs)

    monkeypatch.setattr(meta_registrations, "meta_mm", meta_mm)
    for overload in (torch.ops.aten.mm.dtype, torch.ops.aten.mm.dtype_out):
        monkeypatch.setitem(fake_impls.op_implementations_dict, overload, legacy)
    FakeTensorMode.cache_clear()

    def mm():
        a = torch.empty((1, 16), device="cuda", dtype=torch.bfloat16)
        w = torch.empty((8, 16), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((1, 8), device="cuda", dtype=torch.float32)
        kwargs = {"out": out} if with_out else {}
        return torch.mm(a, w.t(), out_dtype=torch.float32, **kwargs), out

    with FakeTensorMode(), pytest.raises(TypeError, match="meta_mm"):
        mm()
    with dry_run("gfx950", 256):
        result, out = mm()
        assert (result.shape, result.dtype) == ((1, 8), torch.float32)
        if with_out:
            assert result is out
    with FakeTensorMode(), pytest.raises(TypeError, match="meta_mm"):
        mm()


def test_a_scan_identifies_only_the_sizes_the_module_names():
    seen = []
    module = _module(lambda job: seen.append(job["m"]))
    module.scan_sizes = lambda job, low: [low, 7, job["m"] - 1]
    with mock.patch.object(replay, "replay_job") as replayed:
        replay._scan(module, {**_JOB, "m": 16}, 3, frozenset())
    assert seen == [3, 7, 15]
    # No size requested a kernel the row's replay lacks: none is replayed.
    replayed.assert_not_called()


def _padded_m(m, gl, n=7168):
    """getPaddedM (csrc/py_itfs_cu/gemm_common.cu)."""
    pow2 = 1 << (m - 1).bit_length()
    if gl == 1:
        return 8192 if m > 8192 and n > 4096 else pow2
    if m < 16:
        return pow2
    limits = ((256, 16), (1024, 32), (4096, 64))
    grain = next((g for limit, g in limits if m <= limit), 128)
    return -(-m // grain) * grain


def test_gemm_scan_splits_a_range_where_the_padded_lookup_changes():
    from aiter.aot.flydsl import gemm

    # Above 8192 (N > 4096) gl=1 pads to 8192; only the top 128-row block pads
    # (gl=0) to the row's own M.
    assert gemm._lookup_pieces(_padded_m, 8193, 16384) == [
        (8193, 16257),
        (16257, 16384),
    ]
    # gl=1 changes at each power of two; 100 pads to 112 (gl=0), past the range.
    assert gemm._lookup_pieces(_padded_m, 5, 100) == [
        (5, 9),
        (9, 17),
        (17, 33),
        (33, 65),
        (65, 97),
        (97, 100),
    ]


def test_gemm_scan_takes_each_tile_count_ragged_at_both_parities_and_full():
    from aiter.aot.flydsl import gemm

    assert sorted(gemm._tile_sizes(1, 1000, 256, 2)) == [
        *(1, 2, 256),  # count 1
        *(257, 258, 512),  # count 2
        *(769, 770, 999),  # the last count, its tile not filled below 1000
    ]


def test_gemm_scan_covers_the_heuristics_where_a_sparse_table_has_no_row(
    monkeypatch,
):
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_common

    monkeypatch.setattr(
        gemm_op_common, "get_padded_m", lambda m, n, k, gl: _padded_m(m, gl, n)
    )
    job = {
        "table": "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm",
        "kernel_name": "flydsl_mxfp8_128_bpreshuffle_wmma_t256x256x128_cm1_cn1",
        "m": 32768,
        "n": 7168,
        "k": 1024,
    }
    blocks = range(33, 127)  # the 256-row blocks in (8448, 32512]
    # Above 8192, gl=1 pads to 8192: with no row there the heuristics pick,
    # and they tell every 256-row block apart.
    sparse = gemm.scan_sizes({**job, "tuned": ((1, 16, 1), (32768, 256, 1))}, 2)
    assert all(any(b * 256 < m <= (b + 1) * 256 for m in sparse) for b in blocks)
    # With a row at 8192 the lookup finds it there, and only that row's
    # tile counts are scanned.
    dense = gemm.scan_sizes(
        {**job, "tuned": ((1, 16, 1), (8192, 256, 1), (32768, 256, 1))}, 8193
    )
    assert not all(any(b * 256 < m <= (b + 1) * 256 for m in dense) for b in blocks)


def test_int8_csv_rows_reach_the_4wave_kernel_through_public_replay(
    tmp_path, monkeypatch
):
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_a8w8
    from aiter.ops.flydsl import gemm_a8w8_bpreshuffle_4wave as four_wave

    source = _REPO_ROOT / "aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv"
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [
            row
            for row in reader
            if row["q_dtype_w"] == "torch.int8" and row["libtype"] == "flydsl"
        ]
        fieldnames = reader.fieldnames
    assert len(rows) == 3
    path = tmp_path / "a8w8_bpreshuffle_tuned_gemm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    jobs = gemm.parse_csv(str(path))
    assert {(j["m"], j["n"], j["k"], j["kernel_name"]) for j in jobs} == {
        (int(r["M"]), int(r["N"]), int(r["K"]), r["kernelName"]) for r in rows
    }

    launched = []
    run_4wave = four_wave.run_gemm_a8w8_bpreshuffle_4wave

    def record(*args, **kwargs):
        bias = args[6] if len(args) > 6 else kwargs.get("bias")
        launched.append((args[5], bias is not None))
        return run_4wave(*args, **kwargs)

    monkeypatch.setattr(four_wave, "run_gemm_a8w8_bpreshuffle_4wave", record)
    monkeypatch.setenv("AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE", str(path))
    gemm_op_a8w8.get_GEMM_config_with_quant_type.cache_clear()
    try:
        with dry_run("gfx950", 256, python_ops=True):
            for job in jobs:
                with replay.identified_kernels() as kernels:
                    gemm.replay(job)
                assert kernels, job
    finally:
        gemm_op_a8w8.get_GEMM_config_with_quant_type.cache_clear()
    # Each INT8 row packages its kernel without and with a fused bias.
    assert sorted(launched) == sorted(
        (row["kernelName"], bias) for row in rows for bias in (False, True)
    )


def test_bf16_ring_csv_rows_reach_flydsl_through_public_replay(tmp_path):
    # The rg / rk rows used to fail their replay: the ring support checks asked
    # torch.cuda.is_available() (False while the dry run hides the GPUs) and the rk row's
    # split-K reduce was a Triton launch. Run as a wheel build's replay does, in a process
    # with the GPUs hidden (``with torch.cuda.stream(...)`` of the hgemm wrapper needs that).
    from aiter.aot.flydsl.common import replay_env

    configs = _REPO_ROOT / "aiter/configs/model_configs"
    rows, fieldnames = [], None
    for name in (
        "minimax_m3_eagle_bf16_tuned_gemm.csv",
        "minimax_m3_mxfp4_bf16_tuned_gemm.csv",
    ):
        with (configs / name).open(newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames
            rows += [
                row
                for row in reader
                if "_prg_" in row["kernelName"] or "_prk_" in row["kernelName"]
            ]
    assert {"_prg_" in r["kernelName"] for r in rows} == {True, False}
    path = tmp_path / "bf16_tuned_gemm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    code = (
        "import sys\n"
        "from aiter.aot.flydsl import gemm, replay\n"
        "from aiter.aot.flydsl.dry_run import dry_run\n"
        "jobs = gemm.parse_csv(sys.argv[1])\n"
        f"assert len(jobs) == {len(rows)}, len(jobs)\n"
        "with dry_run('gfx950', 256, python_ops=True):\n"
        "    for job in jobs:\n"
        "        with replay.identified_kernels() as kernels:\n"
        "            gemm.replay(job)\n"
        "        assert kernels, job\n"
        # The wheel build also replays the sizes below each row that it serves
        # (m_low): a shuffled lm_head shape tuned from M=8 has no solution at M=1
        # and must be reported as a refusal, not fail the build.
        "for job in jobs:\n"
        "    if job['m_low'] < job['m']:\n"
        "        probe, _ = replay.replay_job(\n"
        "            gemm, {**job, 'm': job['m_low']}, probe=True\n"
        "        )\n"
        "        assert probe['compile_time'] is not None, (job, probe)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=_REPO_ROOT,
        env={**replay_env("gfx950"), "AITER_CONFIG_GEMM_BF16": str(path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def test_4wave_mxfp8_csv_rows_reach_flydsl_through_public_replay(tmp_path):
    # A 4-wave row used to fail its replay: the scale shuffle's Triton launch is another
    # backend's, and the dry run's Triton driver rejects it from under aiter/ops/flydsl.
    # Run as a wheel build's replay does, in a process with the GPUs hidden.
    from aiter.aot.flydsl.common import replay_env

    source = (
        _REPO_ROOT
        / "aiter/configs/model_configs/minimax_m3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
    )
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [
            row for row in reader if row["kernelName"].startswith("flydsl_mxfp8_4w_")
        ]
        fieldnames = reader.fieldnames
    assert rows
    path = tmp_path / "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    code = (
        "import sys\n"
        "from aiter.aot.flydsl import gemm, replay\n"
        "from aiter.aot.flydsl.dry_run import dry_run\n"
        "from aiter.ops.flydsl import gemm_a8w8_mxfp8_4wave as four_wave\n"
        "jobs = gemm.parse_csv(sys.argv[1])\n"
        f"assert len(jobs) == {len(rows)}, len(jobs)\n"
        "launched = []\n"
        "run_4wave = four_wave.run_gemm_a8w8_mxfp8_4wave\n"
        "def record(*args, **kwargs):\n"
        "    launched.append(args[5])\n"
        "    return run_4wave(*args, **kwargs)\n"
        "four_wave.run_gemm_a8w8_mxfp8_4wave = record\n"
        "with dry_run('gfx950', 256, python_ops=True):\n"
        "    for job in jobs:\n"
        "        with replay.identified_kernels() as kernels:\n"
        "            gemm.replay(job)\n"
        "        assert kernels, job\n"
        "assert launched == [job['kernel_name'] for job in jobs], launched\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=_REPO_ROOT,
        env={
            **replay_env("gfx950"),
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE": str(path),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def test_gemm_jobs_of_a_shape_share_its_tuned_sizes():
    """A table of n rows per shape must not hold n**2 tuned sizes: every
    replay process holds the jobs, and every worker forked from it."""
    from aiter.aot.flydsl import gemm

    path = (
        _REPO_ROOT
        / "aiter/configs/model_configs/narrow_n_a4w4_blockscale_tuned_gemm.csv"
    )
    jobs = gemm.parse_csv(str(path))
    by_shape = {}
    for job in jobs:
        shape = (job["n"], job["k"], job["gfx"], job["cu_num"])
        by_shape.setdefault(shape, []).append(job)
    assert any(len(shape_jobs) > 1 for shape_jobs in by_shape.values())
    for shape_jobs in by_shape.values():
        tuned = shape_jobs[0]["tuned"]
        assert {job["m"] for job in shape_jobs} <= {m for m, _, _ in tuned}
        assert all(job["tuned"] is tuned for job in shape_jobs)


def _collects_and_reports(**_job):
    import gc

    gc.collect()
    return {"kernel_name": "k", "compile_time": 0.0, "frozen": gc.get_freeze_count()}


def test_fork_pool_workers_inherit_a_frozen_heap_and_the_parent_gets_it_back():
    import gc

    from aiter.aot.flydsl import common

    # What a full collection leaves frozen with nothing frozen by a caller: not
    # 0 on CPython 3.12, which moves the immortal objects it tracks there.
    own = int(
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import gc; gc.collect(); print(gc.get_freeze_count())",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    gc.collect()
    if gc.get_freeze_count() > own:
        pytest.skip("this process froze objects of its own")
    with mock.patch.object(common, "get_max_workers", return_value=2):
        results = common.run_jobs_parallel(
            _collects_and_reports, [{"kernel_name": "k"}] * 3
        )
    assert [r["compile_time"] for r in results] == [0.0] * 3
    assert all(r["frozen"] > own for r in results)
    gc.collect()
    assert gc.get_freeze_count() == own
    assert common._frozen_by_the_interpreter() == own


def test_fork_pool_leaves_a_caller_s_frozen_heap_frozen():
    import gc

    from aiter.aot.flydsl import common

    gc.freeze()
    try:
        frozen = gc.get_freeze_count()
        made_after = [[] for _ in range(1000)]
        with common._lean_fork_parent("fork"):
            # Nothing more is frozen: it could not be unfrozen on its own.
            assert gc.get_freeze_count() == frozen
        assert gc.get_freeze_count() == frozen
        del made_after
    finally:
        gc.unfreeze()


def test_only_a_fork_pool_freezes_or_takes_the_fork_budget():
    import gc

    from aiter.aot.flydsl import common

    frozen = gc.get_freeze_count()
    with common._lean_fork_parent("forkserver"):
        assert gc.get_freeze_count() == frozen
    with (
        mock.patch.object(common, "get_fork_worker_count_for", return_value=9),
        mock.patch.object(common, "get_worker_count_for", return_value=4),
    ):
        assert common.get_max_workers(100) == 9
        assert common.get_max_workers(100, "fork") == 9
        assert common.get_max_workers(100, "forkserver") == 4
        assert common.get_max_workers(100, "spawn") == 4


# --- worker slots shared by the pools of one build ---------------------------

_HOLD_SLOT = (
    "import fcntl, sys, time\n"
    "f = open(sys.argv[1], 'r+')\n"
    "fcntl.flock(f, fcntl.LOCK_EX)\n"
    "print('held', flush=True)\n"
    "time.sleep(float(sys.argv[2]))\n"
)


def _hold_slot(slot_dir, slot, seconds):
    """Another pool's worker: a process that holds a slot for ``seconds``."""
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _HOLD_SLOT,
            os.path.join(slot_dir, str(slot)),
            str(seconds),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout.readline().strip() == "held"
    return holder


def _logs_its_run(log, seconds=0.2, **_job):
    import time

    with open(log, "a") as f:
        f.write(f"start {time.monotonic()}\n")
    time.sleep(seconds)
    with open(log, "a") as f:
        f.write(f"end {time.monotonic()}\n")
    return {"kernel_name": "k", "compile_time": 0.0}


def _waits_for_a_second_worker(log, **_job):
    """Ends once two workers have started (or after 30 s, alone)."""
    import time

    with open(log, "a") as f:
        f.write(f"start {time.monotonic()}\n")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with open(log) as f:
            if sum(line.startswith("start") for line in f) >= 2:
                break
        time.sleep(0.02)
    with open(log, "a") as f:
        f.write(f"end {time.monotonic()}\n")
    return {"kernel_name": "k", "compile_time": 0.0}


def _most_at_once(log):
    with open(log) as f:
        events = sorted(
            (float(stamp), 1 if kind == "start" else -1)
            for kind, stamp in (line.split() for line in f)
        )
    running = most = 0
    for _, step in events:
        running += step
        most = max(most, running)
    return most


def test_a_pool_runs_as_many_workers_as_the_shared_slots_leave_it(tmp_path):
    from aiter.aot.flydsl import common

    log = str(tmp_path / "log")
    jobs = [{"kernel_name": "k", "log": log}] * 4
    with common.worker_slots(2) as slot_dir:
        assert common.get_max_workers(100) == 2
        assert common.get_max_workers(1) == 1
        # Two slots, both free: the first two workers run together (each
        # waits for the other), and never three.
        results = common.run_jobs_parallel(_waits_for_a_second_worker, jobs)
        assert [r["compile_time"] for r in results] == [0.0] * 4
        assert _most_at_once(log) == 2

        os.remove(log)
        holder = _hold_slot(slot_dir, 0, 120)
        try:
            results = common.run_jobs_parallel(_logs_its_run, jobs)
        finally:
            holder.kill()
            holder.wait()
        assert [r["compile_time"] for r in results] == [0.0] * 4
        assert _most_at_once(log) == 1
    assert common._SLOTS_ENV not in os.environ
    assert not os.path.exists(slot_dir)


def test_a_pool_waits_for_a_slot_instead_of_dropping_its_jobs(tmp_path):
    from aiter.aot.flydsl import common

    log = str(tmp_path / "log")
    with common.worker_slots(1) as slot_dir:
        holder = _hold_slot(slot_dir, 0, 1.0)
        results = common.run_jobs_parallel(
            _logs_its_run, [{"kernel_name": "k", "log": log}] * 2
        )
        # Its workers ran only once the holder had gone.
        still_held = holder.poll() is None
        holder.wait()
    assert not still_held
    assert [r["compile_time"] for r in results] == [0.0] * 2


def _run_in_a_process(body, tmp_path, timeout=120, **env):
    """Run ``body`` (which may hang on a regression) in a process of its own."""
    script = tmp_path / "body.py"
    script.write_text(
        f"import os, sys\nsys.path.insert(0, {str(_REPO_ROOT)!r})\n{body}"
    )
    return subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,  # the caller asserts on what it printed
    )


def test_a_killed_worker_gives_its_slot_back(tmp_path):
    marker = str(tmp_path / "died")
    done = _run_in_a_process(
        f"""
import signal
from aiter.aot.flydsl import common

def dies_once(**_job):
    if not os.path.exists({marker!r}):
        open({marker!r}, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return {{"kernel_name": "k", "compile_time": 0.0}}

with common.worker_slots(1):
    results = common.run_jobs_parallel(dies_once, [{{"kernel_name": "k"}}])
print("RESULT", results[0]["compile_time"])
""",
        tmp_path,
        AITER_FLYDSL_AOT_MAX_RETRIES="2",
    )
    assert "RESULT 0.0" in done.stdout, done.stderr[-2000:]
    assert os.path.exists(marker)


def test_workers_end_with_the_pool_that_supervises_them(tmp_path):
    """A replay process killed outright (an OOM kill) must not leave workers
    running with no deadline, holding the build's slots."""
    import fcntl
    import signal
    import time

    from aiter.aot.flydsl import common

    pid_file = tmp_path / "worker.pid"
    with common.worker_slots(1) as slot_dir:
        script = tmp_path / "pool.py"
        body = f"""
import os, sys, time
sys.path.insert(0, {str(_REPO_ROOT)!r})
from aiter.aot.flydsl import common

def hangs(**_job):
    with open({str(pid_file)!r} + ".tmp", "w") as f:
        f.write(str(os.getpid()))
    os.replace({str(pid_file)!r} + ".tmp", {str(pid_file)!r})
    time.sleep(600)

common.run_jobs_parallel(hangs, [{{"kernel_name": "k"}}])
"""
        script.write_text(body)
        pool = subprocess.Popen([sys.executable, str(script)])
        try:
            deadline = time.monotonic() + 120
            while not pid_file.exists():
                assert time.monotonic() < deadline and pool.poll() is None
                time.sleep(0.05)
            worker = int(pid_file.read_text())
            pool.send_signal(signal.SIGKILL)
            pool.wait()
            deadline = time.monotonic() + 30
            while True:
                fd = os.open(os.path.join(slot_dir, "0"), os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break  # the worker is gone, and its slot free
                except BlockingIOError:
                    assert time.monotonic() < deadline, "the slot stayed held"
                    time.sleep(0.05)
                finally:
                    os.close(fd)
            with pytest.raises(ProcessLookupError):
                os.kill(worker, 0)
        finally:
            if pool.poll() is None:
                pool.kill()
                pool.wait()


def _starts_a_pool_of_its_own(**_job):
    from aiter.aot.flydsl import common

    inner = common.run_jobs_parallel(
        lambda **_: {"kernel_name": "k", "compile_time": 0.0}, [{"kernel_name": "k"}]
    )
    return {"kernel_name": "k", "compile_time": inner[0]["compile_time"]}


def test_a_worker_s_own_pool_does_not_wait_for_the_slot_the_worker_holds(
    tmp_path, monkeypatch
):
    from aiter.aot.flydsl import common

    monkeypatch.setenv("AITER_FLYDSL_AOT_TIMEOUT", "60")
    monkeypatch.setenv("AITER_FLYDSL_AOT_MAX_RETRIES", "0")
    with common.worker_slots(1):
        results = common.run_jobs_parallel(
            _starts_a_pool_of_its_own, [{"kernel_name": "k"}]
        )
    assert results[0]["compile_time"] == 0.0


def test_a_build_s_slots_are_reused_not_replaced(tmp_path):
    from aiter.aot.flydsl import common

    with common.worker_slots(3) as outer:
        with common.shared_worker_slots(50) as inner:
            assert inner == outer
            assert common.get_max_workers(100) == 3
        assert os.environ[common._SLOTS_ENV] == outer
    with common.shared_worker_slots(2) as own:
        assert common.get_max_workers(100) == 2
    assert not os.path.exists(own)


def test_a_vanished_slot_directory_fails_the_pool(tmp_path, monkeypatch):
    from aiter.aot.flydsl import common

    monkeypatch.setenv(common._SLOTS_ENV, str(tmp_path / "gone"))
    with pytest.raises(RuntimeError, match="worker slots"):
        common.run_jobs_parallel(_logs_its_run, [{"kernel_name": "k", "log": "x"}])


@pytest.mark.parametrize(
    ("workers", "expected"),
    [(1, 1), (15, 1), (16, 2), (28, 3), (63, 7), (64, 8), (500, 8)],
)
def test_stages_run_side_by_side_as_far_as_the_budget_carries(workers, expected):
    from aiter.aot.flydsl import common

    assert common.stages_side_by_side(workers, 8) == expected


def _run_aot_with(
    monkeypatch, tmp_path, workers, moe=None, module=None, collect=None, gemm=True
):
    """``run_aot`` over stand-in stages; returns what each saw when it ran."""
    import threading
    import time

    from aiter.aot.flydsl import common, mega_moe
    from aiter.aot.flydsl import moe as moe_module

    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    if gemm:
        # A build that was asked to prebuild the tuned GEMM tables too
        # (AITER_FLYDSL_AOT_PREBUILD_GEMM=1); by default it runs no module.
        monkeypatch.setattr(common, "AOT_MODULES", common.GEMM_MODULES)
    # The MoE and MegaMoE stages are opt-in.
    monkeypatch.setenv(common.PREBUILD_MOE_ENV, "1")
    monkeypatch.setenv(common.PREBUILD_MEGA_MOE_ENV, "1")
    seen = []
    lock = threading.Lock()
    built = threading.Event()

    def note(stage):
        with lock:
            seen.append((stage, built.is_set(), os.environ.get(common._SLOTS_ENV)))

    def run_moe(csv_paths, *, prepared):
        note("moe")
        time.sleep(0.2)
        built.set()
        if moe is not None:
            return moe()
        prepared()
        return 0

    def together():
        # With a budget for every stage at once, the stages after MoE must
        # all be running at the same time to get past this.
        if together_parties:
            together_barrier.wait()

    together_parties = (
        1 + len(common.AOT_MODULES)
        if workers >= 8 * (2 + len(common.AOT_MODULES))
        else 0
    )
    together_barrier = threading.Barrier(max(1, together_parties), timeout=30)

    def run_mega():
        note("mega_moe")
        together()
        return 0

    def default_replay(module_name):
        # Collecting imports kernel modules: two threads importing flydsl at
        # once deadlocked on its import cycle (_DeadlockError).
        assert threading.current_thread() is threading.main_thread()
        if collect is not None:
            collect(module_name)
        return [module_name], [], None

    def run_replay(module_name, jobs, argv, *, env):
        assert jobs == [module_name]
        note(module_name.rsplit(".", 1)[-1])
        together()
        return module(module_name) if module is not None else 0

    monkeypatch.setattr(moe_module, "run", run_moe)
    monkeypatch.setattr(mega_moe, "run", run_mega)
    monkeypatch.setattr(replay, "default_replay", default_replay)
    monkeypatch.setattr(replay, "run", run_replay)
    monkeypatch.setattr(common, "get_max_workers", lambda *_: workers)
    monkeypatch.setattr(common, "assert_no_strict_errata_products", lambda _: None)
    error = None
    try:
        common.run_aot(str(tmp_path / "cache"))
    except (AssertionError, RuntimeError) as e:
        error = e
    assert common._SLOTS_ENV not in os.environ
    return seen, error


def test_run_aot_starts_the_other_stages_once_moe_built_the_host_modules(
    monkeypatch, tmp_path
):
    from aiter.aot.flydsl import common

    seen, error = _run_aot_with(monkeypatch, tmp_path, workers=64)
    assert error is None
    stages = [stage for stage, _, _ in seen]
    assert stages[0] == "moe"
    assert sorted(stages[1:]) == sorted(
        ["mega_moe", *(name.rsplit(".", 1)[-1] for name in common.AOT_MODULES)]
    )
    assert all(built for _, built, _ in seen[1:])
    slot_dirs = {slots for _, _, slots in seen}
    assert len(slot_dirs) == 1 and None not in slot_dirs


def test_a_build_prebuilds_no_gemm_table_unless_asked(monkeypatch, tmp_path):
    """The runtime warms a tuned GEMM shape up at its first lookup, so a
    build replays the MoE tables only and a wheel carries no GEMM kernel."""
    import subprocess
    import sys

    from aiter.aot.flydsl import common

    assert common.GEMM_MODULES == ("aiter.aot.flydsl.gemm",)
    read = "from aiter.aot.flydsl import common; print(common.AOT_MODULES)"
    env = {**os.environ, "AITER_AOT_IMPORT": "1"}
    for value, modules in ((None, ()), ("0", ()), ("1", common.GEMM_MODULES)):
        env.pop(common.PREBUILD_GEMM_ENV, None)
        if value is not None:
            env[common.PREBUILD_GEMM_ENV] = value
        out = subprocess.run(
            [sys.executable, "-c", read],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.stdout.strip().splitlines()[-1] == repr(modules), out.stderr
    seen, error = _run_aot_with(monkeypatch, tmp_path, workers=64, gemm=False)
    assert error is None
    assert sorted(stage for stage, _, _ in seen) == ["mega_moe", "moe"]


def test_run_aot_runs_the_stages_in_turn_on_a_small_budget(monkeypatch, tmp_path):
    from aiter.aot.flydsl import common

    seen, error = _run_aot_with(monkeypatch, tmp_path, workers=8)
    assert error is None
    assert [stage for stage, _, _ in seen] == [
        "moe",
        "mega_moe",
        *(name.rsplit(".", 1)[-1] for name in common.AOT_MODULES),
    ]


def test_run_aot_reports_every_failed_stage_after_all_ran(monkeypatch, tmp_path):
    from aiter.aot.flydsl import common

    seen, error = _run_aot_with(
        monkeypatch,
        tmp_path,
        workers=64,
        module=lambda name: 2 if name.endswith(".gemm") else 0,
    )
    assert len(seen) == 2 + len(common.AOT_MODULES)
    assert isinstance(error, AssertionError)
    assert "FlyDSL GEMM replay failed for 2 arch(es)" in str(error)
    assert "CONV" not in str(error)


def test_run_aot_lets_the_other_stages_run_when_moe_raises(monkeypatch, tmp_path):
    from aiter.aot.flydsl import common

    def moe():
        raise RuntimeError("no toolchain")

    seen, error = _run_aot_with(
        monkeypatch,
        tmp_path,
        workers=64,
        moe=moe,
        module=lambda name: 2 if name.endswith(".gemm") else 0,
    )
    assert len(seen) == 2 + len(common.AOT_MODULES)
    # Both the stage that raised and the one that failed are reported.
    assert isinstance(error, AssertionError)
    assert "RuntimeError: no toolchain" in str(error)
    assert "FlyDSL GEMM replay failed for 2 arch(es)" in str(error)
    assert isinstance(error.__cause__, RuntimeError)


def test_run_aot_reports_a_module_whose_jobs_could_not_be_collected(
    monkeypatch, tmp_path
):
    from aiter.aot.flydsl import common

    def collect(module_name):
        if module_name.endswith(".gemm"):
            raise ValueError("bad table")

    seen, error = _run_aot_with(monkeypatch, tmp_path, workers=8, collect=collect)
    # The other stages still ran.
    assert [stage for stage, _, _ in seen] == [
        "moe",
        "mega_moe",
        *(
            name.rsplit(".", 1)[-1]
            for name in common.AOT_MODULES
            if not name.endswith(".gemm")
        ),
    ]
    assert isinstance(error, AssertionError)
    assert "ValueError: bad table" in str(error)
    assert isinstance(error.__cause__, ValueError)


def test_chunk_gated_delta_h_disk_key_ignores_aiter_num_xcds(monkeypatch):
    # Replay sets AITER_NUM_XCDS and inference leaves it unset; the XCD count is
    # already keyed by the factory's num_xcds argument.
    from aiter.aot.flydsl import aot_cache
    from aiter.ops.flydsl import linear_attention_prefill_kernels  # noqa: F401

    cache = aot_cache._CACHES["chunk_gated_delta_h"]
    key = (128, 128, 64, 64, 8, 4, True, False, True, True, False, True, True)
    key += (False, False, False, False, False, True, True, 1, False, 8)
    monkeypatch.setenv("AITER_NUM_XCDS", "8")
    with_env = cache._disk_key(key, ())
    monkeypatch.delenv("AITER_NUM_XCDS")
    assert cache._disk_key(key, ()) == with_env


def test_blocked_replay_exports_the_carry_kernel(monkeypatch, tmp_path):
    from aiter.aot.flydsl import aot_cache, chunk_gdn_blocked

    seen = []
    real = aot_cache.FlyDSLAotCache._prebuild

    def spy(self, key, make_exe, args):
        seen.append(self.name)
        return real(self, key, make_exe, args)

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(aot_cache.FlyDSLAotCache, "_prebuild", spy)
    _replayed_kernels(chunk_gdn_blocked, _blocked_job(), monkeypatch)
    assert seen.count("chunk_gdn_carry") == 1
    assert seen.count("chunk_gated_delta_h") == 2  # build_map and emit


def test_a6w6_csv_rows_reach_the_4wave_kernel_through_public_replay(
    tmp_path, monkeypatch
):
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_a6w6
    from aiter.ops.flydsl import gemm_a6w6_4wave as four_wave

    source = _REPO_ROOT / "aiter/configs/a6w6_blockscale_tuned_gemm.csv"
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [row for row in reader if row["kernelName"].startswith("flydsl_a6w6_")]
        fieldnames = reader.fieldnames
    rows = rows[:3]
    assert len(rows) == 3
    path = tmp_path / "a6w6_blockscale_tuned_gemm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    jobs = gemm.parse_csv(str(path))
    assert {(j["m"], j["n"], j["k"], j["kernel_name"]) for j in jobs} == {
        (int(r["M"]), int(r["N"]), int(r["K"]), r["kernelName"]) for r in rows
    }

    launched = []
    run_named = four_wave.run_named_gemm_a6w6_4wave

    def record(*args, **kwargs):
        launched.append(args[6])
        return run_named(*args, **kwargs)

    monkeypatch.setattr(four_wave, "run_named_gemm_a6w6_4wave", record)
    monkeypatch.setenv("AITER_CONFIG_GEMM_A6W6", str(path))
    gemm_op_a6w6.clear_gemm_a6w6_config_cache()
    try:
        with dry_run("gfx950", 256, python_ops=True):
            for job in jobs:
                with replay.identified_kernels() as kernels:
                    gemm.replay(job)
                assert kernels, job
    finally:
        gemm_op_a6w6.clear_gemm_a6w6_config_cache()
    assert launched == [job["kernel_name"] for job in jobs]


def test_an_entries_only_replay_runs_one_job_of_each_kind_alone_first(monkeypatch):
    kinds = [{"kernel_name": f"k{i}", "n": 64} for i in range(3)]
    jobs = [{**kind, "m": m} for kind in kinds for m in range(1, 21)]
    # A build's runs: neighbours together, whatever the worker count.
    assert sorted(len(batch) for batch in replay._batches(jobs)) == [12, 16, 16, 16]
    # A replay of the rows alone, which a process waits for: the jobs that
    # build the entries each on their own and first, the other rows of their
    # kinds, which find them built, in full runs.
    batches = replay._batches(jobs, True)
    assert [len(batch) for batch in batches[:3]] == [1, 1, 1]
    assert {batch[0]["kernel_name"] for batch in batches[:3]} == {"k0", "k1", "k2"}
    assert sorted(len(batch) for batch in batches[3:]) == [9, 16, 16, 16]
    assert sorted(j["m"] for batch in batches for j in batch) == sorted(
        j["m"] for j in jobs
    )
    # A kind is of one CU count: host code may cache what it reads of it.
    mixed = [
        {"kernel_name": "k", "cu_num": cu, "m": m} for cu in (80, 256) for m in (1, 2)
    ]
    batches = replay._batches(mixed, True)
    assert [len(batch) for batch in batches] == [1, 1, 1, 1]
    assert all(len({j["cu_num"] for j in batch}) == 1 for batch in batches)


def _switching_module(switches):
    """A replay module whose runtime requests the AOT entry ``k<n>`` at a
    size, n the number of ``switches`` at or below it, and replays recorded."""
    from aiter.aot.flydsl import aot_cache

    def replay_at(job):
        if aot_cache._requested is not None:
            entry = sum(job["m"] >= s for s in switches)
            aot_cache._requested.add(("cache", f"k{entry}"))

    return SimpleNamespace(replay=replay_at, AOT_ARCH_DEFAULT="gfx950")


@pytest.mark.parametrize("switches", [(), (2,), (33, 34, 100), (5, 64)])
def test_an_entries_only_replay_builds_every_entry_below_a_row(monkeypatch, switches):
    """As a build's bisection does, without replaying the sizes it visits."""
    module = _switching_module(switches)
    built = []

    def replay_job(module, job, probe=False):
        built.append(job["m"])
        return {"compile_time": 0.0}, frozenset()  # entries on disk launch nothing

    monkeypatch.setattr(replay, "replay_job", replay_job)
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    probes = replay._replay_batch("a_module", [job], "launch", entries_only=True)[
        "probes"
    ]
    # The row itself, then one size per entry the row did not build: the
    # smallest size of each run below a switch.
    below = sorted({1, *switches} - {s for s in switches if s > 64})
    row_entry = sum(64 >= s for s in switches)
    wanted = [m for m in below if sum(m >= s for s in switches) != row_entry]
    assert built[0] == 64 and sorted(built[1:]) == wanted
    assert len(probes) == len(wanted)


def test_a_build_s_replay_bisects_by_replaying(monkeypatch):
    sizes = []

    def replay_job(module, job, probe=False):
        sizes.append(job["m"])
        return {"compile_time": 0.0}, frozenset({job["m"] >= 2})

    monkeypatch.setattr(replay, "replay_job", replay_job)
    job = {"kernel_name": "launch", "gfx": "gfx950", "m": 64, "m_low": 1}
    name = "aiter.aot.flydsl.fmha_fp8"
    assert replay._replay_batch(name, [job], "launch")["probes"]
    assert sizes[:2] == [64, 1] and 2 in sizes


@pytest.mark.parametrize("arch,cu", [("gfx942", 80), ("gfx950", 256)])
def test_fmha_forward_requests_the_runtime_entries(arch, cu, monkeypatch):
    from aiter.aot.flydsl import aot_cache, fmha

    monkeypatch.delenv(fmha.SHAPES_ENV, raising=False)
    jobs = fmha.collect_jobs([], SimpleNamespace(cu_num=cu, suite="examples"))
    jobs = [job for job in jobs if job["gfx"] == arch]
    assert {job["cu_num"] for job in jobs} == {cu}
    with dry_run(arch, cu), aot_cache.requested_entries() as entries:
        for job in jobs:
            fmha.replay(job)
    assert {name for name, _ in entries} == {
        "fmha_dense_fwd",
        "fmha_varlen_fwd",
        "fmha_batch_prefill_fwd",
    }
    if arch == "gfx942":
        # The short queries need two different split-KV launchers.
        assert sum(name == "fmha_batch_prefill_fwd" for name, _ in entries) >= 3
    else:
        args = SimpleNamespace(
            shape=["dense:1:16:4:128:128:4096:4096"], non_causal=True
        )
        job = next(j for j in fmha.collect_jobs([], args) if j["gfx"] == arch)
        with dry_run(arch, cu), aot_cache.requested_entries() as entries:
            fmha.replay(job)
        assert {name for name, _ in entries} == {"fmha_dense_long_gfx950"}


@pytest.mark.parametrize(
    "arch,cu,expected",
    [("gfx942", 80, (38, 20)), ("gfx942", 304, (38, 24)), ("gfx950", 256, (33, 22))],
)
def test_fmha_model_suite(arch, cu, expected):
    from aiter.aot.flydsl import aot_cache, fmha

    args = SimpleNamespace(cu_num=cu, suite="models")
    jobs = [j for j in fmha.collect_jobs([], args) if j["gfx"] == arch]
    ops = ["varlen"] * 111 + ["prefill"] * 141
    if arch == "gfx942":
        ops += ["varlen"] * 2
    assert [j["op"] for j in jobs] == ops
    assert sum(j["dtype"] == "fp8" for j in jobs) == 14
    assert sum(j.get("big_pool", False) for j in jobs) == 2
    assert max(j["k"] for j in jobs) == 1048576
    keys = {"varlen": set(), "prefill": set()}
    with dry_run(arch, cu):
        for job in jobs:
            with aot_cache.requested_entries() as entries:
                fmha.replay(job)
            assert entries, job
            keys[job["op"]].update(entries)
    assert tuple(map(len, keys.values())) == expected
    fmha.prepare(jobs)
    assert len(jobs) == sum(expected)


@pytest.mark.parametrize("cu", [80, 304])
def test_fmha_deterministic_varlen_matches_public_calls(cu, monkeypatch):
    from aiter.aot.flydsl import aot_cache, fmha
    from aiter.ops import mha
    from aiter.ops.flydsl.kernels import tensor_shim

    monkeypatch.setattr(mha, "_FMHA_ARCH", "gfx942")
    monkeypatch.delenv(fmha.SHAPES_ENV, raising=False)
    args = SimpleNamespace(cu_num=cu, suite="deterministic", expand=True)
    jobs = fmha.collect_jobs([], args)
    assert [(j["gfx"], j["return_lse"]) for j in jobs] == [
        ("gfx942", False),
        ("gfx942", True),
    ]
    defaults = fmha.collect_jobs([], SimpleNamespace(cu_num=cu))
    assert [j for j in defaults if j.get("batch_invariant")] == jobs
    with dry_run("gfx942", cu, python_ops=True), torch.inference_mode():
        with mock.patch.object(tensor_shim, "_preload_launch") as preload:
            fmha.warmup(suite="deterministic", expand=True)
        assert preload.call_count == 2
        with aot_cache.requested_entries() as offline:
            for job in jobs:
                fmha.replay(job)
        assert len(offline) == 2
        # Cached prefix, short windows that normalize to full, and vLLM.
        for b, sq, sk, left in [
            (9, 64, 16384, 4095),
            (10, 3096, 3096, 4095),
            (1, 4098, 4098, 4096),
        ]:
            q = torch.empty(b * sq, 32, 128, device="cuda", dtype=torch.bfloat16)
            kv = q.new_empty((b * sk, 4, 128))
            offsets = torch.empty(b + 1, device="cuda", dtype=torch.int32)
            with aot_cache.requested_entries() as actual:
                for lse in (False, True):
                    mha.flash_attn_varlen_func(
                        q,
                        kv,
                        kv,
                        offsets,
                        offsets,
                        sq,
                        sk,
                        causal=True,
                        window_size=(left, 0),
                        deterministic=True,
                        return_lse=lse,
                    )
            assert actual == offline


@pytest.mark.parametrize(
    "arch,cu,d,dtype",
    [("gfx942", 80, 256, "bf16"), ("gfx950", 256, 128, "fp16")],
)
def test_fmha_mixed_varlen_matches_public_call(arch, cu, d, dtype, monkeypatch):
    from aiter.aot.flydsl import aot_cache, fmha
    from aiter.ops import mha

    monkeypatch.setattr(mha, "_FMHA_ARCH", arch)
    lengths = (4096, 2048, 1024)
    spec = f"varlen:3:8:2:{d}:{d}:4096,2048,1024:4096,2048,1024"
    with dry_run(arch, cu, python_ops=True), torch.inference_mode():
        dt = torch.float16 if dtype == "fp16" else torch.bfloat16
        q, k, v = [
            torch.empty(sum(lengths), heads, d, device="cuda", dtype=dt)
            for heads in (8, 2, 2)
        ]
        cu_q = torch.empty(4, device="cuda", dtype=torch.int32)
        with aot_cache.requested_entries() as actual:
            mha.flash_attn_varlen_func(q, k, v, cu_q, cu_q, 4096, 4096, causal=True)
        with aot_cache.requested_entries() as mixed:
            fmha.replay(
                dict(fmha.parse_shape(spec), dtype=dtype, causal=True, return_lse=False)
            )
        with aot_cache.requested_entries() as uniform:
            fmha.replay(
                dict(
                    fmha.parse_shape(spec.replace("4096,2048,1024", "4096")),
                    dtype=dtype,
                    causal=True,
                    return_lse=False,
                )
            )
    assert actual and actual == mixed and actual != uniform


@pytest.mark.parametrize("arch,cu", [("gfx942", 80), ("gfx950", 256)])
def test_fmha_single_token_expands_vllm_calls(arch, cu, monkeypatch):
    import inspect

    from aiter.aot.flydsl import aot_cache, call_signature, call_warm_up, fmha
    from aiter.ops import mha
    from aiter.ops.flydsl import fmha_kernels

    monkeypatch.setattr(mha, "_FMHA_ARCH", arch)
    with dry_run(arch, cu, python_ops=True), torch.inference_mode():

        def indices(*dims):
            return torch.empty(*dims, device="cuda", dtype=torch.int32)

        def call(b, q, k):
            pages = k // 128
            x = torch.empty(b * q, 8, 128, device="cuda", dtype=torch.bfloat16)
            kv = x.new_empty((b * pages, 128, 2, 128))
            args = (x, kv, kv, indices(b + 1), None, None, q, k)
            kw = {
                "block_table": indices(b, pages),
                "seqlen_k": indices(b),
                "causal": True,
                "softmax_scale": 128**-0.5,
            }
            return args, kw

        args, kw = call(1, 1, 512)
        fn = fmha_kernels.flydsl_mha_batch_prefill
        entry = call_warm_up.ENTRIES["fmha_prefill"]
        bound = call_signature.bind(inspect.signature(fn), args, kw)
        signature = call_signature.capture(entry.name, entry, bound, (), 32768)
        with aot_cache.requested_entries() as expanded:
            for run in fmha.variants(signature, arch, cu):
                run()
        options = SimpleNamespace(
            shape=["vllm:1:8:2:128:128:1:512:128"], expand=True, cu_num=cu
        )
        with aot_cache.requested_entries() as prebuilt:
            for job in fmha.collect_jobs([], options):
                if job["gfx"] == arch:
                    fmha.replay(job)
        assert prebuilt == expanded
        seen = set()
        for b, q, k in [
            (1, 1, 128),
            (1, 1, 512),
            (1, 1, 4096),
            (32, 1, 4096),
            (1, 8, 4096),
            (1, 4096, 32768),
        ]:
            args, kw = call(b, q, k)
            with aot_cache.requested_entries() as actual:
                mha.mha_batch_prefill_func(*args, **kw)
            with aot_cache.requested_entries() as offline:
                spec = f"vllm:{b}:8:2:128:128:{q}:{k}:128"
                fmha.replay(
                    dict(
                        fmha.parse_shape(spec),
                        gfx=arch,
                        dtype="bf16",
                        causal=True,
                        return_lse=False,
                    )
                )
            assert actual and actual == offline and actual <= expanded
            if q == 1:
                seen.update(actual)
        assert len(seen) == (3 if arch == "gfx942" else 2)
        if arch == "gfx950":
            # The flat page-128 call goes to ASM, the following vLLM call must still preload.
            from aiter.ops.flydsl.kernels import tensor_shim

            with mock.patch.object(tensor_shim, "_preload_launch") as preload:
                fmha.warmup(
                    [
                        "prefill:1:8:2:128:128:8:4096:128",
                        "vllm:1:8:2:128:128:8:4096:128",
                    ]
                )
            assert preload.call_count == 1


def test_fmha_worker_preloads_without_executing_attention():
    from aiter.aot.flydsl import aot_cache, fmha
    from aiter.ops.flydsl.kernels import tensor_shim

    shapes = [
        "dense:1:8:2:128:128:512:512",
        "varlen:1:8:2:128:64:8:1024",
        "prefill:1:8:2:128:128:8:129:16",
    ]
    with (
        dry_run("gfx942", 80),
        aot_cache.requested_entries() as launches,
        mock.patch.object(tensor_shim, "_preload_launch") as preload,
    ):
        fmha.warmup(shapes, dtype="fp16", causal=False, return_lse=True)
    assert preload.call_count == len(shapes)
    assert not launches  # The temporary page indices have no values.


def test_fmha_model_shapes_and_cli_override(monkeypatch):
    from aiter.aot.flydsl import fmha

    spec = "varlen:2:32:8:128:64:8:1024"
    monkeypatch.setenv(fmha.SHAPES_ENV, f"{spec} {spec}")
    jobs = fmha.collect_jobs([], None)
    assert [(j["gfx"], j["cu_num"]) for j in jobs] == list(fmha.AOT_ARCHS.items())
    assert all(j["op"] == "varlen" and j["dv"] == 64 for j in jobs)
    args = SimpleNamespace(shape=["prefill:2:8:2:128:128:64:129:16"], dtype="fp16")
    jobs = fmha.collect_jobs([], args)
    assert all(j["page"] == 16 and j["dtype"] == "fp16" for j in jobs)
    for bad in (
        "dense:1:8",
        "varlen:1:8:3:64:64:1:1",
        "prefill:1:8:2:64:64:1:1:0",
        "packed:1:8:2:64:64:8:128",
        "varlen:3:8:2:64:64:8,4:128",
        "dense:2:8:2:64:64:8,4:128",
    ):
        with pytest.raises(ValueError):
            fmha.parse_shape(bad)


def test_requested_entries_names_an_entry_without_building_it(monkeypatch, tmp_path):
    from aiter.aot.flydsl import aot_cache

    monkeypatch.setattr(aot_cache.FlyDSLAotCache, "directory", lambda self: tmp_path)
    monkeypatch.setenv("COMPILE_ONLY", "1")
    cache = aot_cache.FlyDSLAotCache("test_requested_entries")
    made = []
    with aot_cache.requested_entries() as entries:
        cache.launch(("a", 1), lambda: made.append(1), 3)
        cache.launch(("a", 1), lambda: made.append(1), 3)
        cache.launch(("a", 2), lambda: made.append(1), 3)
    assert not made and not list(tmp_path.iterdir())
    assert len(entries) == 2 and {name for name, _ in entries} == {cache.name}
    with (
        pytest.raises(RuntimeError, match="does not nest"),
        aot_cache.requested_entries(),
        aot_cache.requested_entries(),
    ):
        pass


@pytest.fixture
def warm_up_env(tmp_path, monkeypatch):
    """A warm-up whose replay process is recorded instead of started, for
    gfx950 with 256 CUs, an empty cache directory and a tuned conv table."""
    from aiter.aot.flydsl import aot_cache, aot_warm_up
    from aiter.jit import core

    table = tmp_path / "bf16_tuned_conv3d.csv"
    table.write_text("gfx,cu_num,N\n")
    state = SimpleNamespace(table=str(table), commands=[], returncode=0, path=table)

    def run(command, env, **kwargs):
        state.commands.append((command, env))
        return SimpleNamespace(returncode=state.returncode)

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    # Unified attention's stamp is in FlyDSL's cache: not the real one.
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "jit"))
    for name in (
        "AITER_FLYDSL_AOT_RUNTIME_BUILD",
        "AITER_FLYDSL_AOT_CACHE",
        "AITER_AOT_REPLAY",
        "COMPILE_ONLY",
        aot_warm_up.ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    tables = SimpleNamespace(
        AITER_CONFIG_CONV3D_BF16_FILE=str(table),
        AITER_CONFIG_GDN_K5_OPT_FILE=str(tmp_path / "no table"),
    )
    monkeypatch.setattr(core, "AITER_CONFIGS", tables)
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)
    monkeypatch.setattr(aot_warm_up, "_outcomes", {})
    state.new_process = lambda: monkeypatch.setattr(aot_warm_up, "_outcomes", {})
    return state


def _replay_argv(command: list) -> list:
    """The module a warm-up's command runs and its arguments. The command is
    ``python aot_warm_up_child.py <this process's sys.path> <its pid> <module>
    ...``: the replay must import what this process did, and end with it."""
    from aiter.aot.flydsl import aot_warm_up

    assert command[1] == aot_warm_up._CHILD and os.path.isfile(command[1])
    assert command[2] == os.pathsep.join(sys.path)
    assert command[3] == str(os.getpid())
    return command[4:]


def test_a_warm_up_s_replay_runs_on_this_process_s_path(tmp_path):
    """Not on the working directory's, where another aiter may be; its
    ``main()`` gets the arguments ``python -m`` would give the module. It
    does not start for a parent that has ended."""
    from aiter.aot.flydsl import aot_warm_up

    (tmp_path / "here" / "a_replay").mkdir(parents=True)
    (tmp_path / "here" / "a_replay" / "__init__.py").write_text("raise ImportError")
    (tmp_path / "there" / "a_replay").mkdir(parents=True)
    (tmp_path / "there" / "a_replay" / "__init__.py").write_text("")
    (tmp_path / "there" / "a_replay" / "run.py").write_text(
        "import sys\n" "def main():\n" "    print(sys.path[0], *sys.argv[1:])\n"
    )
    paths = os.pathsep.join([str(tmp_path / "there"), *sys.path])

    def run(parent):
        command = [sys.executable, aot_warm_up._CHILD, paths, str(parent)]
        command += ["a_replay.run", "--arch", "gfx950"]
        return subprocess.run(
            command,
            cwd=tmp_path / "here",
            capture_output=True,
            text=True,
            check=False,
        )

    out = run(os.getpid())
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(tmp_path / "there"), "--arch", "gfx950"]
    out = run(os.getpid() + 1)
    assert out.returncode != 0 and not out.stdout and "has ended" in out.stderr


def test_a_warm_up_replays_its_module_once_and_stamps_it(
    warm_up_env, monkeypatch, tmp_path
):
    from aiter.aot.flydsl import aot_cache, aot_warm_up

    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    [(command, env)] = warm_up_env.commands
    # No table to name, and jobs made for this device's CU count.
    assert _replay_argv(command) == ["aiter.aot.flydsl.pa_decode_plan"] + [
        "--arch",
        "gfx950",
        "--entries-only",
        "--cu-num",
        "256",
    ]
    # The replay process of the arch: aiter imported for it, the GPUs hidden.
    assert env["GPU_ARCHS"] == "gfx950" and env["AITER_AOT_REPLAY"] == "1"
    assert env["HIP_VISIBLE_DEVICES"] == "" and env[aot_warm_up.ENV] == "0"
    assert env["AITER_FLYDSL_AOT_CACHE_DIR"] == str(tmp_path / "aot")

    # Another process finds the stamp; another device does not.
    warm_up_env.new_process()
    outcome = aot_warm_up.warm_up_module("pa_decode_plan")
    assert outcome == aot_warm_up.ALREADY_WARMED_UP and len(warm_up_env.commands) == 1
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 80)
    warm_up_env.new_process()
    aot_warm_up.warm_up_module("pa_decode_plan")
    assert warm_up_env.commands[-1][0][-2:] == ["--cu-num", "80"]


def test_fmha_only_replays_configured_model_on_miss(warm_up_env, monkeypatch):
    from aiter.aot.flydsl import aot_cache, fmha

    def miss():
        cache = aot_cache.FlyDSLAotCache("test_fmha_warm_up")
        cache._warm_up_module = "fmha"
        return cache._warm_up()

    monkeypatch.delenv(fmha.SHAPES_ENV, raising=False)
    assert not miss() and not warm_up_env.commands
    for length, expected in ((128, 1), (128, 1), (1024, 2)):
        warm_up_env.new_process()
        spec = f"dense:1:8:2:128:128:{length}:{length}"
        monkeypatch.setenv(fmha.SHAPES_ENV, spec)
        assert miss()
        assert len(warm_up_env.commands) == expected
        assert warm_up_env.commands[-1][1][fmha.SHAPES_ENV] == spec


def test_a_module_with_a_tuned_table_replays_the_one_the_runtime_reads(warm_up_env):
    from aiter.aot.flydsl import aot_warm_up

    assert aot_warm_up.warm_up_module("conv") == aot_warm_up.WARMED_UP
    command = _replay_argv(warm_up_env.commands[-1][0])
    assert command[:5] == ["aiter.aot.flydsl.conv", "--arch", "gfx950"] + [
        "--csv",
        warm_up_env.table,
    ]
    # An edited table is warmed up again; one that is not there has no job.
    warm_up_env.path.write_text("gfx,cu_num,N\ngfx950,256,1\n")
    warm_up_env.new_process()
    aot_warm_up.warm_up_module("conv")
    assert len(warm_up_env.commands) == 2
    assert aot_warm_up.warm_up_module("chunk_gdn_h") == aot_warm_up.NO_JOB
    assert len(warm_up_env.commands) == 2


@pytest.mark.parametrize(
    "name, value",
    [
        ("AITER_FLYDSL_AOT_WARM_UP", "0"),
        ("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0"),  # the tuners
        ("AITER_FLYDSL_AOT_CACHE", "0"),  # nothing would be exported
        ("AITER_AOT_REPLAY", "1"),  # a replay process itself
    ],
)
def test_warm_up_is_off(warm_up_env, monkeypatch, name, value):
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setenv(name, value)
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.OFF
    assert not warm_up_env.commands
    # Asked at each call: a tuner sets its variable after aiter is imported.
    monkeypatch.delenv(name)
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP


def test_a_failed_warm_up_is_not_repeated(warm_up_env):
    """Else every rank waiting for the lock, and every later run, would
    replay a module one of whose jobs cannot be replayed."""
    from aiter.aot.flydsl import aot_warm_up

    warm_up_env.returncode = 1
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.FAILED
    assert len(warm_up_env.commands) == 1
    warm_up_env.new_process()
    warm_up_env.returncode = 0
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.FAILED
    assert len(warm_up_env.commands) == 1
    # Removing the .failed file, which names the log, runs it again.
    [failed] = (warm_up_env.path.parent / "aot").rglob("*.failed")
    assert "exit 1" in failed.read_text() and ".log" in failed.read_text()
    failed.unlink()
    warm_up_env.new_process()
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    assert len(warm_up_env.commands) == 2


def test_a_failed_warm_up_is_tried_again_later(warm_up_env, monkeypatch):
    """The failure may have been the host's; one that repeats is a job's."""
    from aiter.aot.flydsl import aot_warm_up

    def later(seconds):
        before = failed.stat().st_mtime - seconds
        os.utime(failed, (before, before))
        warm_up_env.new_process()
        return aot_warm_up.warm_up_module("pa_decode_plan")

    warm_up_env.returncode = 1
    aot_warm_up.warm_up_module("pa_decode_plan")
    [failed] = (warm_up_env.path.parent / "aot").rglob("*.failed")
    stamp = failed.with_suffix(".done")
    assert later(3599) == aot_warm_up.FAILED and len(warm_up_env.commands) == 1
    # A success clears it.
    warm_up_env.returncode = 0
    assert later(3601) == aot_warm_up.WARMED_UP and len(warm_up_env.commands) == 2
    assert stamp.exists() and not failed.exists()
    stamp.unlink()

    # A value that is not a number is the default, not an error.
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_RETRY", "soon")
    assert aot_warm_up._seconds("AITER_FLYDSL_AOT_WARM_UP_RETRY", 3600) == 3600
    # At once, when asked: but not by a rank that waited for the lock while
    # that try failed, and three times in all.
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_RETRY", "0")
    warm_up_env.returncode = 1
    warm_up_env.new_process()
    aot_warm_up.warm_up_module("pa_decode_plan")
    assert len(warm_up_env.commands) == 3
    waiting_since = failed.stat().st_mtime - 5
    assert aot_warm_up._stamped(stamp, since=waiting_since) == aot_warm_up.FAILED
    for commands in (4, 5, 5):
        assert later(10) == aot_warm_up.FAILED
        assert len(warm_up_env.commands) == commands
    assert failed.read_text().startswith("3 ")


def test_a_declared_variable_warms_the_module_up_again(warm_up_env, monkeypatch):
    """Entries are filed under the variables their caches declare."""
    from aiter.aot.flydsl import aot_warm_up
    from aiter.aot.flydsl.sources import COMMON_ENV

    aot_warm_up.warm_up_module("pa_decode_plan")
    monkeypatch.setenv(COMMON_ENV[0], "another value")
    warm_up_env.new_process()
    aot_warm_up.warm_up_module("pa_decode_plan")
    assert len(warm_up_env.commands) == 2


def test_a_compile_only_launch_leaves_the_warm_up_for_later(warm_up_env, monkeypatch):
    """A preload on another thread has COMPILE_ONLY on for the process."""
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert aot_warm_up.warm_up_module("pa_decode_plan") is None
    assert not warm_up_env.commands
    monkeypatch.delenv("COMPILE_ONLY")
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    assert len(warm_up_env.commands) == 1


def test_a_warm_up_that_raises_is_settled_as_failed(warm_up_env, monkeypatch):
    """E.g. a tuned table that cannot be merged, which the op itself gets
    over: nothing may raise into its launch, and it is not asked again."""
    from aiter.aot.flydsl import aot_warm_up
    from aiter.jit import core

    class Tables:
        asked = 0

        @property
        def AITER_CONFIG_CONV3D_BF16_FILE(self):
            Tables.asked += 1
            raise FileNotFoundError("no such table")

    monkeypatch.setattr(core, "AITER_CONFIGS", Tables())
    assert aot_warm_up.warm_up_module("conv") == aot_warm_up.FAILED
    assert aot_warm_up.warm_up_module("conv") == aot_warm_up.FAILED
    assert Tables.asked == 1 and not warm_up_env.commands


def test_cu_num_selects_the_jobs_of_a_device(monkeypatch):
    seen = {}

    def replay_arch(module_name, jobs, arch, label, entries_only=False):
        seen.update(jobs=jobs, arch=arch, entries_only=entries_only)
        return 0

    jobs = [
        {"kernel_name": "a", "gfx": "gfx950", "cu_num": 256},
        {"kernel_name": "b", "gfx": "gfx950", "cu_num": 80},
    ]
    asked = []

    def collect_jobs(paths, args):
        asked.append(replay.job_cu_num(args, 256))
        return list(jobs)

    module = SimpleNamespace(DEFAULT_CSVS=[], LABEL="t", collect_jobs=collect_jobs)
    argv = ["--entries-only", "--cu-num", "80", "--arch", "gfx950"]
    monkeypatch.setattr(sys, "argv", ["replay", *argv])
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(replay, "replay_arch", replay_arch)
    with pytest.raises(SystemExit) as exited:
        replay.main("a_module", "a replay")
    assert exited.value.code == 0
    # The module is told the count, and the jobs of another are dropped.
    assert asked == [80]
    assert seen == {"jobs": jobs[1:], "arch": "gfx950", "entries_only": True}
    assert replay.job_cu_num(None, 256) == 256
    assert replay.job_cu_num(SimpleNamespace(cu_num=None), 256) == 256


@pytest.mark.parametrize(
    "name",
    [
        "qkv_front",
        "gdn_fused_prefill",
        "fmha_fp8",
        "unified_attention",
        "fp8_extend",
        "muse_attention",
    ],
)
def test_a_module_without_a_table_makes_its_jobs_for_the_cu_count(name):
    """Else ``--cu-num`` would drop every job, and a device with another CU
    count than the largest of its arch would be warmed up with nothing."""
    module = importlib.import_module(f"aiter.aot.flydsl.{name}")
    args = SimpleNamespace(cu_num=80, shape=[])
    jobs = module.collect_jobs([], args)
    assert jobs and {job["cu_num"] for job in jobs} == {80}
    largest = module.collect_jobs([], None)
    # Unified attention's split keys depend on the CU count (the resident round
    # the router splits against): the key count may differ per device.
    if name != "unified_attention":
        assert len(largest) == len(jobs)
    assert {job["cu_num"] for job in largest} == {module._CU_NUM}


def test_fp8_extend_enrolls_one_job_per_launcher_key():
    """The Muse key space: 2 KV-head counts x full/sliding window.
    Replay each job and count the distinct kernels it requests."""
    from aiter.aot.flydsl import fp8_extend

    jobs = fp8_extend.default_jobs()
    assert len(jobs) == 4
    keys = set()
    for job in jobs:
        result, kernels = replay.replay_job(fp8_extend, job)
        assert result["compile_time"] is not None and kernels, result
        assert not result.get("other_backend") and not result.get("unsupported")
        keys |= kernels
    assert len(keys) == 4


def test_fp8_extend_run_only_gate_serves_enrolled_keys_only():
    """Run-only serves the keys the jobs enroll and declines any other."""
    from aiter.aot.flydsl import fp8_extend
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    def call(
        job=None, *, num_seqs=2, scale=fp8_extend._SOFTMAX_SCALE, hkv=None, window=None
    ):
        job = job or fp8_extend.default_jobs()[0]
        hkv = hkv or job["num_kv_heads"]
        fp8 = torch.float8_e4m3fn
        # vLLM's K|V-packed page, as the replay builds it.
        kv = torch.empty(8, hkv, 16, 128, dtype=fp8, device="meta")
        k = kv[..., :64].permute(0, 2, 1, 3)
        q = torch.empty(8, hkv * 8, 64, dtype=fp8, device="meta")
        return kernels._fp8_extend_aot_built(
            q, k, scale, window or job["window_size"], num_seqs
        )

    for job in fp8_extend.default_jobs():
        assert call(job)
    job = fp8_extend.default_jobs()[0]
    assert not call(job, num_seqs=256)  # another logb bucket
    assert not call(job, scale=0.5)
    assert not call(job, hkv=8)
    # The enrolled layout with only the window changed: 1024 is not enrolled.
    assert not call(job, window=(1023, 0))


def test_fp8_extend_gate_rejects_malformed_inputs(monkeypatch):
    """Metadata the launcher would misread: every case differs from an accepted
    control in one attribute (GPU-free, meta tensors)."""
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    monkeypatch.setattr(kernels, "_device_of", lambda t: ("gfx950", None))
    kernels._FP8_EXTEND_GATE_MEMO.clear()
    fp8, i32, hkv, heads = torch.float8_e4m3fn, torch.int32, 2, 16

    def gate(**over):
        a = {
            "q": torch.empty(8, heads, 64, dtype=fp8, device="meta"),
            "k": torch.empty(8, 16, hkv, 64, dtype=fp8, device="meta"),
            "v": torch.empty(8, 16, hkv, 64, dtype=fp8, device="meta"),
            "out": torch.empty(8, heads, 64, dtype=torch.bfloat16, device="meta"),
            "cu_seqlens_q": torch.empty(3, dtype=i32, device="meta"),
            "max_seqlen_q": 4,
            "seqused_k": torch.empty(2, dtype=i32, device="meta"),
            "causal": True,
            "window_size": (-1, -1),
            "block_table": torch.empty(2, 4, dtype=i32, device="meta"),
            "softcap": 0,
            "q_descale": torch.empty(1, device="meta"),
            "k_descale": torch.empty(1, device="meta"),
            "v_descale": torch.empty(1, device="meta"),
            "num_kv_heads": hkv,
            "block_size": 16,
            "num_seqs": 2,
            "q_scales": None,
            "alibi_slopes": None,
            "output_scale": None,
            "qq_bias": None,
            "sinks": None,
            "shuffled_kv_cache": False,
            "skip_reduce": False,
            "softmax_scale": 0.125,
            "max_seqlen_k": 64,
        }
        a.update(over)
        return kernels._fp8_extend_gate(**a)

    assert gate() == (True, "")
    # Identical strides, fewer pages in V.
    v = torch.empty(4, 16, hkv, 64, dtype=fp8, device="meta")
    assert gate(v=v) == (False, "kv shape")
    # A 129-byte K/V token stride and a padded Q row stride truncate in // 4.
    kv = torch.empty(8 * 16 * 129 * hkv, dtype=fp8, device="meta")
    k = kv.as_strided((8, 16, hkv, 64), (16 * 129 * hkv, 129 * hkv, 64, 1))
    assert gate(k=k, v=k) == (False, "stride alignment")
    qq = torch.empty(8 * (heads * 64 + 2), dtype=fp8, device="meta")
    q = qq.as_strided((8, heads, 64), (heads * 64 + 2, 64, 1))
    assert gate(q=q) == (False, "stride alignment")
    # Contiguous but not rank 1.
    assert gate(seqused_k=torch.empty(2, 2, dtype=i32, device="meta")) == (
        False,
        "index rank",
    )
    assert gate(cu_seqlens_q=torch.empty(1, 3, dtype=i32, device="meta")) == (
        False,
        "index rank",
    )
    # A descale on another device is rejected, also after the valid call above
    # populated the memo.
    assert len(kernels._FP8_EXTEND_GATE_MEMO) >= 1
    assert gate() == (True, "")
    assert gate(q_descale=torch.empty(1, device="cpu")) == (False, "descales")
    assert gate(k_descale=torch.empty(1, device="cpu")) == (False, "descales")
    assert gate() == (True, "")


@functools.cache
def _ua_jobs():
    """default_jobs() steers every split job (~10 s): once per test run."""
    from aiter.aot.flydsl import unified_attention

    return tuple(unified_attention.default_jobs(256))


def _split_jobs():
    return [job for job in _ua_jobs() if job["num_kv_splits"] > 1]


def _job_splits(job, cu_num=256):
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    group, heads = job["group"], job["num_kv_heads"]
    wgs = kernels._packed_q_block_wgs(heads, group, job["total_q"])
    return kernels._packed_kv_splits(wgs, job["max_seqlen_k"], 3 * cu_num)


def test_unified_attention_split_jobs_steer_the_router_to_their_split_count():
    """Each split job is only a key if the router's own heuristic picks its
    count at the job's shape, in the job's batch_chunks bucket and at its
    rescale threshold."""
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )
    from aiter.ops.flydsl.unified_attention_kernels import (
        _SCAN_LANES,
        _SPLIT_CHOICES,
        _bucket_batch_chunks,
    )

    jobs = _split_jobs()
    assert jobs
    for job in jobs:
        assert job["out_dtype_str"] == "bf16"
        assert job["num_kv_splits"] in _SPLIT_CHOICES[1:]
        assert _job_splits(job) == job["num_kv_splits"], job["kernel_name"]
        assert job["kernel_name"].endswith(f"_s{job['num_kv_splits']}")
        # A causal split call has more rows than sequences (the no-decode proof).
        assert job["total_q"] >= job["num_seqs"] + job["causal"]
        assert job["max_seqlen_q"] > 1
        chunks = _bucket_batch_chunks(job["num_seqs"], job["causal"])
        assert f"_bc{chunks}_" in job["kernel_name"]
        assert f"_thr{_fp8_rescale_threshold(job['max_seqlen_k']):g}_" in (
            job["kernel_name"]
        )
        assert job["num_seqs"] < chunks * _SCAN_LANES
    # Every split job is bf16: f16 keeps the single-pass body.
    assert all(
        job["num_kv_splits"] == 1 for job in _ua_jobs() if job["out_dtype_str"] == "f16"
    )
    names = [job["kernel_name"] for job in _ua_jobs()]
    assert len(names) == len(set(names))


def test_unified_attention_split_jobs_are_what_run_only_serves():
    from aiter.ops.flydsl import unified_attention_kernels as kernels
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )

    for job in _split_jobs():
        heads, group, page = job["num_kv_heads"], job["group"], job["page"]
        strides = (
            kernels._packed_kv_strides(heads, 128, page)
            if job["kv_layout"] == "packed"
            else None
        )
        assert kernels._split_aot_built(
            heads,
            group,
            page,
            strides,
            job["causal"],
            job["num_kv_splits"],
            _fp8_rescale_threshold(job["max_seqlen_k"]),
        ), job["kernel_name"]

    dense = (4, 8, 64, None, True)
    assert kernels._split_aot_built(*dense, 2, 4.0)
    assert not kernels._split_aot_built(*dense, 1, 4.0)
    assert not kernels._split_aot_built(*dense, 5, 4.0)  # not a split choice
    assert not kernels._split_aot_built(*dense, 4, 6.0)  # past the short-KV cap
    assert kernels._split_aot_built(*dense, 2, 6.0)
    assert not kernels._split_aot_built(8, 8, 64, None, True, 2, 4.0)  # dense Hkv=8
    # A sub-page key is enrolled only for the (Hkv, group) pairs of _AOT_SUBPAGE_HEADS,
    # and only causal.
    sub = kernels._packed_kv_strides(4, 128, 16)
    assert kernels._split_aot_built(4, 8, 16, sub, True, 2, 4.0)
    assert not kernels._split_aot_built(4, 8, 16, sub, False, 2, 4.0)
    assert not kernels._split_aot_built(
        2, 8, 16, kernels._packed_kv_strides(2, 128, 16), True, 2, 4.0
    )
    # Strides other than vLLM's K|V-packed page have no split key.
    assert not kernels._split_aot_built(4, 8, 64, (1, 2, 3), True, 2, 4.0)
    # A group the packed body does not take.
    assert not kernels._split_aot_built(4, 1, 64, None, True, 2, 4.0)


def _launched_splits(monkeypatch, job, run_only):
    """num_kv_splits of the launcher the router asks for at ``job``'s shape.
    Nothing runs: the launcher is replaced, and the call is a dry run."""
    from aiter.aot.flydsl import unified_attention
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    keys = []

    def capture(*key, **variant):
        keys.append(variant.get("num_kv_splits", 1))
        return lambda *args, **kwargs: None

    monkeypatch.setattr(kernels, "_kernel", capture)
    monkeypatch.setattr(kernels._flydsl_runtime, "run_only", run_only)
    with dry_run(job["gfx"], job["cu_num"], python_ops=True):
        unified_attention.replay(job)
    assert len(keys) == 1, "the router declined the call"
    return keys[0]


def _under_filled(layout="dense", num_kv_heads=4, **overrides):
    base = next(
        job
        for job in _ua_jobs()
        if job["group"] == 8
        and job["causal"]
        and job["kv_layout"] == layout
        and job["page"] == 64
        and job["out_dtype_str"] == "bf16"
        and job["num_kv_splits"] == 1
        and job["uniform"]
    )
    # One sequence of 2048 query rows over 32768 keys: a grid far below one resident round.
    return {
        **base,
        "num_kv_heads": num_kv_heads,
        "num_seqs": 1,
        "total_q": 2048,
        "max_seqlen_q": 2048,
        "max_seqlen_k": 32768,
        "uniform": True,
        **overrides,
    }


def test_unified_attention_run_only_serves_enrolled_split_shapes(monkeypatch):
    """Run-only keeps the split of an enrolled under-filled shape, and runs a shape
    whose split key no job builds single-pass (not declined)."""
    job = _under_filled()
    assert _launched_splits(monkeypatch, job, run_only=True) > 1
    # Dense Hkv=8: its single-pass key is served, its split keys are not built.
    other = _under_filled(num_kv_heads=8, total_q=1024)
    assert _launched_splits(monkeypatch, other, run_only=False) > 1
    assert _launched_splits(monkeypatch, other, run_only=True) == 1


def test_unified_attention_split_choice_is_the_same_in_jit_and_run_only(monkeypatch):
    """On the enrolled keys the two modes pick the same split count, over a grid
    of shapes spanning the single-pass boundary and every split count."""
    seen = set()
    for total_q, kv in itertools.product(
        (256, 512, 1024, 2048, 4096), (4096, 4160, 8192, 12288, 16384, 24576, 32768)
    ):
        job = _under_filled(total_q=total_q, max_seqlen_q=total_q, max_seqlen_k=kv)
        jit = _launched_splits(monkeypatch, job, run_only=False)
        assert _launched_splits(monkeypatch, job, run_only=True) == jit, (total_q, kv)
        seen.add(jit)
    assert {1, 2, 3, 4, 6, 8} <= seen


def test_muse_attention_jobs_cover_the_27_jobs():
    from aiter.aot.flydsl import muse_attention as m

    jobs = m.default_jobs(256)
    assert len(jobs) == 27
    main_jobs = [j for j in jobs if not j.get("reduce") and not j.get("balanced")]
    red_jobs = [j for j in jobs if j.get("reduce")]
    bal_jobs = [j for j in jobs if j.get("balanced")]
    assert len(main_jobs) == 16 and len(red_jobs) == 2 and len(bal_jobs) == 9
    assert {
        (j["num_kv_heads"], j["page"], j["window"], j["gate"]) for j in main_jobs
    } == {
        (h, p, w, g)
        for h in (4, 2)
        for p in (16, 64)
        for w in (0, 2048)
        for g in (False, True)
    }
    assert {j["has_gate"] for j in red_jobs} == {False, True}
    assert len({j["kernel_name"] for j in jobs}) == 27
    assert all(
        j["cu_num"] == 256
        and j["gfx"] == "gfx950"
        and j["group"] == 8
        and j["softmax_scale"] == 0.125
        and j["num_seqs"] == (8 if j.get("reduce") else 2)
        and j["max_seqlen_q"] == 8
        and j["max_seqlen_k"] == 4096
        for j in jobs
    )


def test_muse_attention_replay_calls_the_public_router(monkeypatch):
    import torch

    import aiter.ops.unified_attention as public_ua
    from aiter.aot.flydsl import muse_attention as m

    calls = []
    orig_empty = torch.empty

    def cpu_empty(*shape, dtype=None, device=None, **kw):
        return orig_empty(*shape, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(
        public_ua,
        "unified_attention",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    m.replay(m.default_jobs(256)[0])
    assert len(calls) == 1
    args, kw = calls[0]
    # positional order: q,k,v,out,cuq,max_q,seqused,max_k,softmax_scale,...
    assert args[7] == 4096  # max_seqlen_k
    assert args[8] == 0.125  # softmax_scale
    assert args[12] == 0.0 and args[13] is None  # softcap, q_descale
    assert args[14] is not None and args[15] is not None  # k/v descales
    assert kw["shuffled_kv_cache"] is True and kw["backend"] == "flydsl"
    assert kw["segments"] == 1


def test_the_planner_s_jobs_follow_the_cu_count():
    from aiter.aot.flydsl import pa_decode_plan

    args = SimpleNamespace(cu_num=80)
    jobs = pa_decode_plan.collect_jobs([], args)
    assert jobs and {job["cu_num"] for job in jobs} == {80}
    assert all(job["capacity"] <= job["batch"] * 80 for job in jobs)
    largest = pa_decode_plan.collect_jobs([], None)
    assert {job["cu_num"] for job in largest} == set(pa_decode_plan.AOT_ARCHS.values())


def test_a_cache_that_cannot_be_written_is_not_warmed_up(
    warm_up_env, monkeypatch, tmp_path
):
    """It says so once, naming the prebuild that fills it."""
    from aiter.aot.flydsl import aot_warm_up

    logged = []
    monkeypatch.setattr(
        aot_warm_up.logger, "log", lambda level, message: logged.append(message)
    )
    (tmp_path / "aot").write_text("not a directory")
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.SKIPPED
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.SKIPPED
    assert not warm_up_env.commands
    [message] = logged
    command = "GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.pa_decode_plan --cu-num 256"
    assert command in message
    # A directory that exists and denies writing, to another module.
    (tmp_path / "aot").unlink()
    monkeypatch.setattr(aot_warm_up.os, "access", lambda path, mode: False)
    assert aot_warm_up.warm_up_module("gdn_fused_prefill") == aot_warm_up.SKIPPED
    assert not warm_up_env.commands and len(logged) == 2


def test_a_replay_that_fills_flydsl_s_cache_is_stamped_there(
    warm_up_env, monkeypatch, tmp_path
):
    """Unified attention has no AOT cache: clearing FlyDSL's cache must warm
    it up again, and AOT mode 0 must not turn it off."""
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE", "0")
    assert aot_warm_up.warm_up_module("unified_attention") == aot_warm_up.WARMED_UP
    assert len(warm_up_env.commands) == 1
    assert list((tmp_path / "jit").rglob("*.done"))
    assert not list((tmp_path / "aot").rglob("*.done"))
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.OFF
    assert len(warm_up_env.commands) == 1
    # With FlyDSL's disk cache off, nothing would keep what it compiles.
    for stamp in (tmp_path / "jit").rglob("*.done"):
        stamp.unlink()
    warm_up_env.new_process()
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    assert aot_warm_up.warm_up_module("unified_attention") == aot_warm_up.OFF
    assert len(warm_up_env.commands) == 1


def test_a_rank_does_not_wait_without_end_for_the_lock(warm_up_env, monkeypatch):
    """For replays that hang, or one whose process was stopped: it gives up
    after the time a replay may take, and its launches build what they miss."""
    import fcntl

    from aiter.aot.flydsl import aot_warm_up

    logged = []
    monkeypatch.setattr(
        aot_warm_up.logger, "log", lambda level, message: logged.append(message)
    )
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_TIMEOUT", "0.2")
    monkeypatch.setattr(aot_warm_up, "_LOCK_POLL_SECONDS", 0.05)
    lock = warm_up_env.path.parent / "held.lock"
    with open(lock, "a") as other, aot_warm_up._replay_lock(lock) as locked:
        assert locked
        # Another open of the file is another holder, as another process is.
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(lock, "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with aot_warm_up._replay_lock(lock) as locked:
            assert not locked
    # A warm-up that cannot get it is settled, with nothing run.
    monkeypatch.setattr(
        aot_warm_up, "_replay_lock", lambda path, *_: contextlib.nullcontext(False)
    )
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.SKIPPED
    assert not warm_up_env.commands and "another process held" in logged[-1]


def test_a_fork_during_a_warm_up_does_not_keep_its_lock(monkeypatch):
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setattr(aot_warm_up, "_locks", {})  # restored after the test
    monkeypatch.setattr(aot_warm_up, "_locks_guard", aot_warm_up._locks_guard)
    held = aot_warm_up.key_lock("a warm-up")
    with held, aot_warm_up._locks_guard:
        aot_warm_up._unlock_in_child()
        again = aot_warm_up.key_lock("a warm-up")
        assert again is not held and again.acquire(blocking=False)
        again.release()


def test_a_device_the_replay_has_no_job_for_is_not_warmed_up(
    warm_up_env, monkeypatch, tmp_path
):
    from aiter.aot.flydsl import aot_cache, aot_warm_up

    # An unknown CU count: the jobs would be made for another device, and all
    # fail, which leaves a .failed file.
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 0)
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.SKIPPED
    # A module whose job list is for another arch: no replay to start, and no
    # stamp for it. A kernel family's other targets have its jobs.
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 80)
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx942")
    assert aot_warm_up.warm_up_module("fmha_fp8") == aot_warm_up.NO_JOB
    assert not warm_up_env.commands
    assert not list((tmp_path / "aot").rglob("*.done"))
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx1250-strict")
    warm_up_env.new_process()
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP


def test_a_path_entry_that_is_no_string_is_left_out(warm_up_env, monkeypatch):
    """It names nothing to import from, and cannot be joined."""
    from aiter.aot.flydsl import aot_warm_up

    monkeypatch.setattr(sys, "path", [*sys.path, pathlib.Path("/somewhere")])
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    [(command, _)] = warm_up_env.commands
    assert command[2] == os.pathsep.join(sys.path[:-1])


def test_a_cache_s_first_miss_warms_its_module_up(monkeypatch):
    from aiter.aot.flydsl import aot_cache, aot_warm_up

    asked = []
    monkeypatch.setattr(
        aot_warm_up, "warm_up_module", lambda name: asked.append(name) or True
    )
    plain = aot_cache.FlyDSLAotCache("test_warm_up_none")
    assert not plain._warm_up() and not asked
    cache = aot_cache.FlyDSLAotCache("test_warm_up_hook")
    cache._warm_up_module = "pa_decode_plan"
    # A process that may not build does not warm up either.
    monkeypatch.setenv("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0")
    assert not cache._warm_up() and not asked
    monkeypatch.delenv("AITER_FLYDSL_AOT_RUNTIME_BUILD")
    assert cache._warm_up()  # the entry is looked up again
    assert not cache._warm_up()
    assert asked == ["pa_decode_plan"]


def test_every_replay_module_is_built_by_a_build_or_a_warm_up():
    """``sources.WARM_UP_MODULES`` is all that says what warms up: each
    module there is a replay no build runs, with the table it replays by
    default and caches that exist."""
    from aiter.aot.flydsl import aot_cache, common
    from aiter.aot.flydsl.sources import AOT_CACHES, WARM_UP_MODULES
    from aiter.jit.core import AITER_CONFIGS

    here = pathlib.Path(common.__file__).parent
    replays = {
        path.stem for path in here.glob("*.py") if "_replay.main(" in path.read_text()
    }
    # A module is warmed up at its op's first launch, or call by call (the
    # GEMM tables); a build runs the latter only when asked to.
    shapes = {name.rsplit(".", 1)[-1] for name in common.GEMM_MODULES}
    built = {name.rsplit(".", 1)[-1] for name in common.AOT_MODULES}
    assert built <= shapes
    assert replays == shapes | set(WARM_UP_MODULES) and not shapes & set(
        WARM_UP_MODULES
    )
    caches = [cache for spec in WARM_UP_MODULES.values() for cache in spec["caches"]]
    assert len(caches) == len(set(caches)) and set(caches) <= set(AOT_CACHES)
    assert aot_cache._WARM_UP_OF_CACHE["conv3d_implicit_gfx950"] == "conv"
    for name, spec in WARM_UP_MODULES.items():
        module = importlib.import_module(f"aiter.aot.flydsl.{name}")
        assert callable(module.main), name  # aot_warm_up_child calls it directly
        table = spec.get("table")
        tables = [getattr(AITER_CONFIGS, table)] if table else []
        assert list(module.DEFAULT_CSVS) == tables, name
        # Only an op without an AOT cache fills FlyDSL's own.
        assert bool(spec.get("jit")) == (not spec["caches"]), name
        # A job list is for the archs it names; a table's rows name their own.
        archs = getattr(module, "AOT_ARCHS", None) or [module.AOT_ARCH_DEFAULT]
        assert ("archs" in spec) == (table is None), name
        assert table or set(spec["archs"]) == set(archs), name


def test_warm_up_all_says_what_each_module_came_to(warm_up_env, monkeypatch, capsys):
    """What a server calls as it starts; the command line fails unless every
    module has its entries."""
    from aiter.aot.flydsl import aot_warm_up
    from aiter.aot.flydsl.sources import WARM_UP_MODULES

    outcomes = aot_warm_up.warm_up_all()
    assert list(outcomes) == list(WARM_UP_MODULES)
    for name in ("chunk_gdn_h", "chunk_gdn_blocked"):
        assert outcomes.pop(name) == aot_warm_up.NO_JOB  # no table here
    assert set(outcomes.values()) == {aot_warm_up.WARMED_UP}
    assert aot_warm_up.warm_up_all(["conv"]) == {"conv": aot_warm_up.WARMED_UP}

    def main(*argv):
        monkeypatch.setattr(sys, "argv", ["aot_warm_up", *argv])
        with pytest.raises(SystemExit) as exited:
            aot_warm_up.main()
        return exited.value.code, capsys.readouterr().out

    assert main("conv", "fmha_fp8") == (0, "conv: warmed up\nfmha_fp8: warmed up\n")
    assert main("no_such_module")[0] == 2
    monkeypatch.setenv(aot_warm_up.ENV, "0")
    assert main("conv") == (1, "conv: off\n")


def test_the_unified_attention_launch_asks_for_its_warm_up_once(monkeypatch):
    from aiter.aot.flydsl import aot_warm_up
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    asked, settled = [], [None, aot_warm_up.WARMED_UP]
    monkeypatch.setattr(
        aot_warm_up, "warm_up_module", lambda name: asked.append(name) or settled.pop(0)
    )
    monkeypatch.setattr(kernels, "_warmed_up", False)
    monkeypatch.setattr(kernels, "_get_kernel", lambda *key, **kw: (key, kw))
    # Not settled (COMPILE_ONLY): the next launch asks again; then no more.
    assert kernels._kernel(8, 4, causal=True) == ((8, 4), {"causal": True})
    assert not kernels._warmed_up
    kernels._kernel(8, 4)
    kernels._kernel(8, 4)
    assert kernels._warmed_up and asked == ["unified_attention"] * 2


def test_processes_that_start_together_run_one_warm_up(tmp_path):
    """Ranks meeting a cold cache at once: one runs the replay, the others
    wait for its lock and find the stamp."""
    (tmp_path / "replay_process.py").write_text(
        "import os, time\n"
        "with open(os.environ['FAKE_REPLAY_RUNS'], 'a') as f:\n"
        "    f.write('run\\n')\n"
        "time.sleep(2)\n"
    )
    script = (
        "import sys\n"
        "from aiter.aot.flydsl import aot_warm_up\n"
        "aot_warm_up._CHILD = sys.argv[1]\n"
        "outcome = aot_warm_up.warm_up_module('pa_decode_plan')\n"
        "assert outcome in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP)\n"
    )
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    for name in ("COMPILE_ONLY", "AITER_AOT_REPLAY", "AITER_FLYDSL_AOT_RUNTIME_BUILD"):
        env.pop(name, None)
    env.update(
        AITER_FLYDSL_AOT_WARM_UP="1",
        AITER_FLYDSL_AOT_CACHE="1",
        AITER_FLYDSL_AOT_CACHE_DIR=str(tmp_path / "aot"),
        FLYDSL_GPU_ARCH="gfx950",
        CU_NUM="256",
        FAKE_REPLAY_RUNS=str(tmp_path / "runs"),
        PYTHONPATH=os.pathsep.join([repo, env.get("PYTHONPATH", "")]),
    )
    command = [sys.executable, "-c", script, str(tmp_path / "replay_process.py")]
    ranks = [subprocess.Popen(command, env=env) for _ in range(4)]
    assert [rank.wait(timeout=300) for rank in ranks] == [0] * 4
    assert (tmp_path / "runs").read_text() == "run\n"
    assert len(list((tmp_path / "aot").rglob("*.done"))) == 1


def test_unified_attention_split_jobs_cover_every_key_the_router_reaches():
    """Walk each batch_chunks bucket's full num_seqs range through the router's own
    split decision: every split key ``_split_aot_built`` approves must be built by a
    job (a run-only miss raises instead of falling back), and every split job key
    must be reachable."""
    from aiter.aot.flydsl import unified_attention as ua
    from aiter.ops.flydsl import unified_attention_kernels as kernels
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _fp8_rescale_threshold,
    )

    slots, hkv = 3 * 256, 4

    def key_of(job):
        return (
            job["group"],
            job["causal"],
            kernels._bucket_batch_chunks(job["num_seqs"], job["causal"]),
            job["uniform"] if job["causal"] else False,
            job["num_kv_splits"],
            _fp8_rescale_threshold(job["max_seqlen_k"]),
        )

    built = {
        key_of(job)
        for job in _ua_jobs()
        if job["num_kv_splits"] > 1
        and job["kv_layout"] == "dense"
        and job["num_kv_heads"] == hkv
        and job["page"] == 64
    }
    # The reviewer's repro: group 16, causal, B=256, total_q=767, max_seqlen_q=3,
    # KV 4160 (two splits), ragged, bucket 8.
    repro_wgs = kernels._packed_q_block_wgs(hkv, 16, 767)
    assert kernels._packed_kv_splits(repro_wgs, 4160, slots) == 2
    assert kernels._bucket_batch_chunks(256, True) == 8
    assert (16, True, 8, False, 2, _fp8_rescale_threshold(4160)) in built

    reached = set()
    for group in (16, 8, 4):
        block_q = 128 // group
        for causal in (True, False):
            thr_kvs = [
                (thr, kv)
                for thr, kv0 in ua._kv_lens().items()
                for kv in ua._split_kv_candidates(thr, kv0)
            ]
            for num_seqs in range(1, kernels._MAX_BATCH_NONCAUSAL + 1):
                chunks = kernels._bucket_batch_chunks(num_seqs, causal)
                if chunks is None:
                    continue
                extra = int(causal)
                # q-block count boundaries: the split count only moves with them.
                first = -(-(num_seqs + extra) // block_q)
                for c in range(first, 1 + slots // hkv):
                    wgs = kernels._packed_q_block_wgs(hkv, group, (c - 1) * block_q + 1)
                    if wgs >= slots:
                        break
                    # Every total_q of the block shares the workgroup count and the
                    # compiled key, so one valid shape per uniformity stands for all.
                    for uniform in (True, False) if causal else (False,):
                        if not any(
                            ua._batch_shape(causal, uniform, num_seqs, total_q)
                            is not None
                            for total_q in range(
                                max(num_seqs + extra, (c - 1) * block_q + 1),
                                c * block_q + 1,
                            )
                        ):
                            continue
                        for thr, kv in thr_kvs:
                            splits = kernels._packed_kv_splits(wgs, kv, slots)
                            if splits > 1 and kernels._split_aot_built(
                                hkv, group, 64, None, causal, splits, thr
                            ):
                                reached.add(
                                    (group, causal, chunks, uniform, splits, thr)
                                )
    missing = reached - {k for k in built}
    assert not missing, sorted(missing)
    assert not (built - reached), sorted(built - reached)


def test_unified_attention_base_jobs_launch_one_pass():
    """A job labelled ``num_kv_splits=1`` is the single-pass key only if the router
    does not split its shape: a grid below one resident round with a long KV does,
    and the replay would build the split key and leave the single-pass one missing
    (a run-only miss on short-KV calls)."""
    from aiter.aot.flydsl import unified_attention as ua
    from aiter.ops.flydsl import unified_attention_kernels as kernels

    jobs = [job for job in _ua_jobs() if job["num_kv_splits"] == 1]
    assert jobs
    wrong = []
    for job in jobs:
        # Replay's own shape rule for a job that does not carry one.
        max_seqlen_q = job.get("max_seqlen_q", ua._PREFILL_SEQLEN_Q)
        total_q = job.get(
            "total_q", max_seqlen_q * job["num_seqs"] - (0 if job["uniform"] else 1)
        )
        wgs = kernels._packed_q_block_wgs(job["num_kv_heads"], job["group"], total_q)
        splits = kernels._packed_kv_splits(wgs, job["max_seqlen_k"], 3 * job["cu_num"])
        if splits != 1:
            wrong.append((job["kernel_name"], splits))
    assert not wrong, f"{len(wrong)} of {len(jobs)} base jobs split: {wrong[:5]}"


def test_unified_attention_split_workspace_is_capped_in_both_modes(monkeypatch):
    """The split workspace is sized by num_seqs * max_seqlen_q, not the token count,
    so a ragged non-causal batch (one long sequence among decode rows) can ask for
    gigabytes. Past _FP8_AUTOSPLIT_MAX_WS_BYTES the call keeps the single-pass key
    in JIT and run-only alike. Metadata only: the dry run allocates no workspace."""
    from aiter.ops.flydsl import unified_attention_kernels as kernels
    from aiter.ops.flydsl.kernels.flash_attn_func_fp8_gfx950 import (
        _FP8_AUTOSPLIT_MAX_WS_BYTES,
    )

    # Reviewer's shape: 384 sequences of lengths [385] + [1] * 383, 32/4 heads, KV 8192.
    huge = _under_filled(
        causal=False,
        uniform=False,
        num_seqs=384,
        total_q=768,
        max_seqlen_q=385,
        max_seqlen_k=8192,
    )
    wgs = kernels._packed_q_block_wgs(4, 8, huge["total_q"])
    assert kernels._packed_kv_splits(wgs, 8192, 3 * 256) == 4
    ws_bytes = 4 * kernels.dualwave_splitk_workspace_elems(384, 32, 385, 4)
    assert ws_bytes > _FP8_AUTOSPLIT_MAX_WS_BYTES  # 4.65 GiB
    for run_only in (False, True):
        assert _launched_splits(monkeypatch, huge, run_only=run_only) == 1, run_only

    # The same grid with short query rows is far under the cap and still splits.
    small = {**huge, "total_q": 768, "max_seqlen_q": 2}
    assert 4 * kernels.dualwave_splitk_workspace_elems(384, 32, 2, 4) < (
        _FP8_AUTOSPLIT_MAX_WS_BYTES
    )
    jit = _launched_splits(monkeypatch, small, run_only=False)
    assert jit > 1
    assert _launched_splits(monkeypatch, small, run_only=True) == jit
