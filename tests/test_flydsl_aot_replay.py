"""FlyDSL AOT replay: how it hooks into FlyDSL's launches, which errors at a
size inside a row's range it may report as the runtime refusing that size, and
the command line its per-arch processes get.

These run on CPU: each launch happens inside ``dry_run`` and compiles nothing.
"""

import contextlib
import csv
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


def test_the_dry_run_answers_a_launch_s_raw_stream_query(monkeypatch):
    from aiter.ops.flydsl.kernels import tensor_shim

    def no_gpu(_index):
        raise RuntimeError("HIP error: no ROCm-capable device is detected")

    monkeypatch.setattr(tensor_shim, "_get_current_raw_stream", no_gpu)
    with dry_run("gfx950", 256):
        assert isinstance(tensor_shim.current_stream_arg(), fx.Stream)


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
        launched.append(args[5])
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
    assert launched == [job["kernel_name"] for job in jobs]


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

    assert gc.get_freeze_count() == 0
    with mock.patch.object(common, "get_max_workers", return_value=2):
        results = common.run_jobs_parallel(
            _collects_and_reports, [{"kernel_name": "k"}] * 3
        )
    assert [r["compile_time"] for r in results] == [0.0] * 3
    assert all(r["frozen"] > 0 for r in results)
    assert gc.get_freeze_count() == 0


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

    with common._lean_fork_parent("forkserver"):
        assert gc.get_freeze_count() == 0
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
        monkeypatch.setattr(common, "AOT_MODULES", common.SHAPE_WARM_UP_MODULES)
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

    assert common.SHAPE_WARM_UP_MODULES == ("aiter.aot.flydsl.gemm",)
    read = "from aiter.aot.flydsl import common; print(common.AOT_MODULES)"
    env = {**os.environ, "AITER_AOT_IMPORT": "1"}
    for value, modules in ((None, ()), ("0", ()), ("1", common.SHAPE_WARM_UP_MODULES)):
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
    from aiter.ops.flydsl import aot_cache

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


def test_requested_entries_names_an_entry_without_building_it(monkeypatch, tmp_path):
    from aiter.ops.flydsl import aot_cache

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
    from aiter.jit import core
    from aiter.ops.flydsl import aot_cache, aot_warm_up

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
    from aiter.ops.flydsl import aot_warm_up

    assert command[1] == aot_warm_up._CHILD and os.path.isfile(command[1])
    assert command[2] == os.pathsep.join(sys.path)
    assert command[3] == str(os.getpid())
    return command[4:]


def test_a_warm_up_s_replay_runs_on_this_process_s_path(tmp_path):
    """Not on the working directory's, where another aiter may be, and with
    the arguments ``python -m`` would give the module. It does not start for
    a parent that has ended."""
    from aiter.ops.flydsl import aot_warm_up

    (tmp_path / "here" / "a_replay").mkdir(parents=True)
    (tmp_path / "here" / "a_replay" / "__init__.py").write_text("raise ImportError")
    (tmp_path / "there" / "a_replay").mkdir(parents=True)
    (tmp_path / "there" / "a_replay" / "__init__.py").write_text("")
    (tmp_path / "there" / "a_replay" / "run.py").write_text(
        "import sys\n"
        "if __name__ == '__main__':\n"
        "    print(sys.path[0], *sys.argv[1:])\n"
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
    from aiter.ops.flydsl import aot_cache, aot_warm_up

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


def test_a_module_with_a_tuned_table_replays_the_one_the_runtime_reads(warm_up_env):
    from aiter.ops.flydsl import aot_warm_up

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
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(name, value)
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.OFF
    assert not warm_up_env.commands
    # Asked at each call: a tuner sets its variable after aiter is imported.
    monkeypatch.delenv(name)
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP


def test_a_failed_warm_up_is_not_repeated(warm_up_env):
    """Else every rank waiting for the lock, and every later run, would
    replay a module one of whose jobs cannot be replayed."""
    from aiter.ops.flydsl import aot_warm_up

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
    from aiter.ops.flydsl import aot_warm_up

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
    from aiter.aot.flydsl.sources import COMMON_ENV
    from aiter.ops.flydsl import aot_warm_up

    aot_warm_up.warm_up_module("pa_decode_plan")
    monkeypatch.setenv(COMMON_ENV[0], "another value")
    warm_up_env.new_process()
    aot_warm_up.warm_up_module("pa_decode_plan")
    assert len(warm_up_env.commands) == 2


def test_a_compile_only_launch_leaves_the_warm_up_for_later(warm_up_env, monkeypatch):
    """A preload on another thread has COMPILE_ONLY on for the process."""
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert aot_warm_up.warm_up_module("pa_decode_plan") is None
    assert not warm_up_env.commands
    monkeypatch.delenv("COMPILE_ONLY")
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    assert len(warm_up_env.commands) == 1


def test_a_warm_up_that_raises_is_settled_as_failed(warm_up_env, monkeypatch):
    """E.g. a tuned table that cannot be merged, which the op itself gets
    over: nothing may raise into its launch, and it is not asked again."""
    from aiter.jit import core
    from aiter.ops.flydsl import aot_warm_up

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
    "name", ["qkv_front", "gdn_fused_prefill", "fmha_fp8", "unified_attention"]
)
def test_a_module_without_a_table_makes_its_jobs_for_the_cu_count(name):
    """Else ``--cu-num`` would drop every job, and a device with another CU
    count than the largest of its arch would be warmed up with nothing."""
    module = importlib.import_module(f"aiter.aot.flydsl.{name}")
    args = SimpleNamespace(cu_num=80, shape=[])
    jobs = module.collect_jobs([], args)
    assert jobs and {job["cu_num"] for job in jobs} == {80}
    largest = module.collect_jobs([], None)
    assert len(largest) == len(jobs)
    assert {job["cu_num"] for job in largest} == {module._CU_NUM}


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
    from aiter.ops.flydsl import aot_warm_up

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
    from aiter.ops.flydsl import aot_warm_up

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

    from aiter.ops.flydsl import aot_warm_up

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
        aot_warm_up,
        "_replay_lock",
        lambda path, ran=None: contextlib.nullcontext(False),
    )
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.SKIPPED
    assert not warm_up_env.commands and "another process held" in logged[-1]


def test_a_fork_during_a_warm_up_does_not_keep_its_lock(monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    held = aot_warm_up._lock
    monkeypatch.setattr(aot_warm_up, "_lock", held)  # restored after the test
    with held:
        aot_warm_up._unlock_in_child()
        assert aot_warm_up._lock is not held
        assert aot_warm_up._lock.acquire(blocking=False)
        aot_warm_up._lock.release()


def test_a_device_the_replay_has_no_job_for_is_not_warmed_up(
    warm_up_env, monkeypatch, tmp_path
):
    from aiter.ops.flydsl import aot_cache, aot_warm_up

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
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setattr(sys, "path", [*sys.path, pathlib.Path("/somewhere")])
    assert aot_warm_up.warm_up_module("pa_decode_plan") == aot_warm_up.WARMED_UP
    [(command, _)] = warm_up_env.commands
    assert command[2] == os.pathsep.join(sys.path[:-1])


def test_a_cache_s_first_miss_warms_its_module_up(monkeypatch):
    from aiter.ops.flydsl import aot_cache, aot_warm_up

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
    from aiter.aot.flydsl import common
    from aiter.aot.flydsl.sources import AOT_CACHES, WARM_UP_MODULES
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops.flydsl import aot_cache

    here = pathlib.Path(common.__file__).parent
    replays = {
        path.stem for path in here.glob("*.py") if "_replay.main(" in path.read_text()
    }
    # A module is warmed up at its op's first launch, or shape by shape at a
    # tuned lookup; a build runs the latter only when asked to.
    shapes = {name.rsplit(".", 1)[-1] for name in common.SHAPE_WARM_UP_MODULES}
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
    from aiter.aot.flydsl.sources import WARM_UP_MODULES
    from aiter.ops.flydsl import aot_warm_up

    outcomes = aot_warm_up.warm_up_all()
    assert list(outcomes) == list(WARM_UP_MODULES)
    assert outcomes.pop("chunk_gdn_h") == aot_warm_up.NO_JOB  # no table here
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
    from aiter.ops.flydsl import aot_warm_up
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
        "from aiter.ops.flydsl import aot_warm_up\n"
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


# --- The warm-up of a tuned GEMM shape (aot_warm_up.warm_up_shape) and what
# an --entries-only replay of one does beyond a module's.


def test_only_keeps_the_jobs_with_the_cells():
    jobs = [
        {"n": 64, "k": 128, "cu_num": 256, "m": 1},
        {"n": 64, "k": 256, "cu_num": 256, "m": 1},
        {"n": 64, "k": 128, "cu_num": 80, "m": 2},
    ]
    assert replay._only(jobs, []) == jobs
    assert replay._only(jobs, ["cu_num=256"]) == jobs[:2]
    # What a warm-up asks: the shape of a lookup, on this device.
    assert replay._only(jobs, ["n=64", "k=128", "cu_num=256"]) == jobs[:1]
    # A job without the cell, or with a blank one (a table reads it as its
    # default), is kept: dropping it would build too little.
    jobs = [
        {"n": 64, "w_scale_block": "32x32"},
        {"n": 64, "w_scale_block": ""},
        {"n": 64},
        {"n": 64, "w_scale_block": "1x32"},
    ]
    assert replay._only(jobs, ["n=64", "w_scale_block=32x32"]) == jobs[:3]


def _other_backend_module(limit, switches=(), fails_at=()):
    """A replay module whose runtime serves the sizes from ``limit`` up with
    another backend (no AOT entry), requests the entry ``k<n>`` below it (n
    the number of ``switches`` at or below the size) and raises at the sizes
    in ``fails_at``."""
    from aiter.ops.flydsl import aot_cache

    def replay_at(job):
        if job["m"] in fails_at:
            raise ValueError(f"no kernel for M={job['m']}")
        if aot_cache._requested is not None and job["m"] < limit:
            entry = sum(job["m"] >= s for s in switches)
            aot_cache._requested.add(("cache", f"k{entry}"))

    return SimpleNamespace(
        replay=replay_at,
        AOT_ARCH_DEFAULT="gfx950",
        describe=lambda job: f"M={job['m']}",
    )


@pytest.mark.parametrize("probe_only", [False, True])
def test_an_entries_only_replay_visits_the_sizes_below_a_row_that_requests_nothing(
    monkeypatch, probe_only
):
    """A row of another backend, or one the runtime refuses at its own size:
    a build's replay still replays the smallest size it serves, and the
    runtime may fall back to a FlyDSL kernel anywhere below it."""
    module = _other_backend_module(limit=64, switches=(20,))
    built = []

    def replay_job(module, job, probe=False):
        built.append((job["m"], probe))
        return {"compile_time": 0.0}, frozenset()

    monkeypatch.setattr(replay, "replay_job", replay_job)
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    job["probe_only"] = probe_only
    outcome = replay._replay_batch("a_module", [job], "launch", entries_only=True)
    # A row of another backend (probe_only) is not replayed at its own size.
    assert [m for m, probe in built if not probe] == ([] if probe_only else [64])
    # Both entries below it are built: at the smallest size, and at the switch.
    assert sorted(m for m, probe in built if probe) == [1, 20]
    assert len(outcome["probes"]) == 2 and len(outcome["results"]) == 1


def test_a_size_that_fails_below_a_row_fails_unless_the_runtime_refuses_it(
    monkeypatch,
):
    module = _other_backend_module(limit=100, fails_at=(1,))
    module.REFUSALS = ()
    monkeypatch.setattr(
        replay, "replay_job", lambda *a, **k: ({"compile_time": 0.0}, frozenset())
    )
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    [probe] = replay._replay_batch("a_module", [job], "launch", entries_only=True)[
        "probes"
    ]
    # As at a size a build's replay visits: a stand-in of the dry run that
    # an upgrade broke must not pass for the runtime refusing the size.
    assert probe["compile_time"] is None and probe["shape"] == "M=1"
    assert probe["unidentified"] == "ValueError: no kernel for M=N"
    # A limit the module names is the runtime refusing the size.
    module.REFUSALS = (r"^ValueError: no kernel for M=",)
    [probe] = replay._replay_batch("a_module", [job], "launch", entries_only=True)[
        "probes"
    ]
    assert "refused" in probe and probe["compile_time"] == 0.0
    # And so is a NotImplementedError, as at a row's own size.
    assert "refused" in replay._unidentified(
        module, job, 1, ("NotImplementedError", "x")
    )


def test_a_probe_only_row_that_falls_back_at_its_own_size_is_built_there(monkeypatch):
    """Its own size was not replayed, so its entries are not built yet."""
    module = _switching_module(switches=())  # the same entry at every size
    built = []
    monkeypatch.setattr(
        replay,
        "replay_job",
        lambda module, job, probe=False: (
            built.append(job["m"]) or {"compile_time": 0.0},
            frozenset(),
        ),
    )
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    job = {"kernel_name": "other", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    replay._replay_batch(
        "a_module", [dict(job, probe_only=True)], "x", entries_only=True
    )
    assert built == [1]  # one size of the range builds the entry they share
    built.clear()
    replay._replay_batch("a_module", [job], "x", entries_only=True)
    assert built == [64]  # a FlyDSL row built it at its own size


def test_an_entries_only_replay_tells_a_row_that_requests_no_kernel(monkeypatch):
    """A row whose entry is on disk launches nothing there, so launching
    nothing is not it: the row must name no entry either."""
    monkeypatch.setattr(
        replay, "replay_job", lambda *a, **k: ({"compile_time": 0.0}, frozenset())
    )
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    for module, unreached in (
        (_switching_module(switches=()), False),  # names an entry: on disk
        (_other_backend_module(limit=0), True),  # names none at any size
    ):
        monkeypatch.setattr(replay.importlib, "import_module", lambda name, m=module: m)
        [row] = replay._replay_batch("a_module", [job], "x", entries_only=True)[
            "results"
        ]
        assert row["unreached"] is unreached


def test_cells_match_as_the_tables_read_them():
    assert replay.cell_matches(None, "32x32") and replay.cell_matches("", "32x32")
    assert replay.cell_matches("0", "128x128")  # a merge's cell for a missing column
    assert replay.cell_matches("nan", "128x128")
    assert replay.cell_matches("32x32", "32x32") and not replay.cell_matches(
        "1x32", "32x32"
    )
    assert replay.cell_matches("1", "True") and replay.cell_matches("True", "True")
    assert not replay.cell_matches("False", "True") and not replay.cell_matches(
        "1", "False"
    )
    assert replay.cell_matches("torch.BFloat16", "torch.bfloat16")


def test_a_size_another_backend_serves_requests_no_entry(monkeypatch):
    def replay_at(job):
        raise RuntimeError("no stream")

    module = SimpleNamespace(replay=replay_at, AOT_ARCH_DEFAULT="gfx950")
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256}
    with replay._entry_identifier(module, job) as identify:
        assert identify(8) == ("RuntimeError", "no stream")
        monkeypatch.setattr(replay, "_in_other_backend", lambda error: True)
        assert identify(8) == frozenset()


def test_gemm_probe_jobs_are_the_rows_of_other_backends(tmp_path):
    from aiter.aot.flydsl import gemm

    table = tmp_path / "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
    head = "gfx,cu_num,M,N,K,w_scale_block,libtype,kernelId,splitK,us,kernelName"
    rows = [
        "gfx950,256,16,1024,4096,128x128,flydsl,mxfp8,1,1.0,flydsl_a",
        "gfx950,256,64,1024,4096,128x128,opus,3,1,1.0,opus_b",
        "gfx950,256,128,1024,4096,128x128,flydsl,mxfp8,1,1.0,flydsl_c",
    ]
    table.write_text("\n".join([head, *rows]) + "\n")
    assert [(j["m"], j["m_low"]) for j in gemm.parse_csv(str(table))] == [
        (16, 1),
        (128, 65),
    ]
    [probe] = gemm.probe_jobs(str(table))
    # The opus row's own range, with what its caller passes a FlyDSL row.
    assert (probe["m"], probe["m_low"], probe["kernel_name"]) == (64, 17, "opus_b")
    assert probe["probe_only"] and probe["x_block"] == 128
    assert not any(j.get("probe_only") for j in gemm.parse_csv(str(table)))


def test_probe_jobs_run_in_full_runs_and_only_when_filling_the_cache(monkeypatch):
    jobs = [{"kernel_name": f"other{m}", "m": m, "probe_only": True} for m in range(20)]
    jobs.append({"kernel_name": "flydsl", "m": 1})
    batches = replay._batches(jobs, True)
    # Each is of a kind of its own, but builds at most a fallback: no fork each.
    assert [len(b) for b in batches[:1]] == [1] and batches[0][0][
        "kernel_name"
    ] == "flydsl"
    assert sorted(len(b) for b in batches[1:]) == [4, 16]

    seen = {}

    def replay_arch(module_name, jobs, arch, label, entries_only=False):
        seen[entries_only] = [job["kernel_name"] for job in jobs]
        return 0

    row = {"kernel_name": "a", "gfx": "gfx950", "cu_num": 256, "m": 1}
    module = SimpleNamespace(
        DEFAULT_CSVS=[__file__],
        LABEL="t",
        parse_csv=lambda path: [dict(row)],
        probe_jobs=lambda path: [{**row, "kernel_name": "b", "probe_only": True}],
    )
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(replay, "replay_arch", replay_arch)
    for argv in (["--arch", "gfx950"], ["--arch", "gfx950", "--entries-only"]):
        monkeypatch.setattr(sys, "argv", ["replay", *argv])
        with pytest.raises(SystemExit):
            replay.main("a_module", "a replay")
    assert seen == {False: ["a"], True: ["a", "b"]}


def test_only_and_entries_only_reach_the_per_arch_replay(monkeypatch):
    seen = {}

    def replay_arch(module_name, jobs, arch, label, entries_only=False):
        seen.update(jobs=jobs, arch=arch, entries_only=entries_only)
        return 0

    jobs = [
        {"kernel_name": "a", "gfx": "gfx950", "cu_num": 256, "m": 1},
        {"kernel_name": "b", "gfx": "gfx950", "cu_num": 80, "m": 1},
    ]
    module = SimpleNamespace(
        DEFAULT_CSVS=[], LABEL="t", collect_jobs=lambda paths, args: list(jobs)
    )
    argv = ["--entries-only", "--only", "cu_num=80", "--arch", "gfx950"]
    monkeypatch.setattr(sys, "argv", ["replay", *argv])
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(replay, "replay_arch", replay_arch)
    with pytest.raises(SystemExit) as exited:
        replay.main("a_module", "a replay")
    assert exited.value.code == 0
    assert seen == {"jobs": jobs[1:], "arch": "gfx950", "entries_only": True}


def test_a_shape_has_rows_as_the_replay_will_select_them(tmp_path):
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_common

    table = tmp_path / "bf16_tuned_gemm.csv"
    head = "gfx,cu_num,M,N,K,bias,w_scale_block,q_dtype_w,libtype"
    rows = [
        "gfx950,256,1,64,128,1,0,torch.float8_e4m3fn,flydsl",  # as a merge writes
        "gfx950,256,1,64.0,256.0,False,32x32,torch.float8_e4m3fn,flydsl",
        "gfx950,256,1,64,512,False,32x32,torch.float8_e4m3fn,opus",
        "gfx942,80,1,64,1024,False,32x32,torch.float8_e4m3fn,flydsl",
    ]
    table.write_text("\n".join([head, *rows]) + "\n")
    bf16 = gemm._TABLES["bf16_tuned_gemm"]

    def has(n, k, gfx="gfx950", cu=256, **cells):
        return gemm_op_common._has_tuned_rows(bf16, str(table), n, k, cells, gfx, cu)

    assert has(64, 128, bias="True") and not has(64, 128, bias="False")
    assert has(64, 128, w_scale_block="128x128")  # 0: the column's default
    assert has(64, 256, bias="False", w_scale_block="32x32")
    assert not has(64, 256, w_scale_block="1x32") and not has(64, 2048)
    # What gemm_a8w8_ASM asks of every shape: no int8 row, no replay process.
    assert not has(64, 128, q_dtype_w="torch.int8")
    assert has(64, 128, q_dtype_w="torch.float8_e4m3fn")
    # Rows of other backends alone, or of another device: nothing to build.
    assert not has(64, 512)
    assert not has(64, 1024) and has(64, 1024, gfx="gfx942", cu=80)
    assert not has(64, 128, cu=128)
    # A table that replays every row falls back to FlyDSL from any of them.
    every = gemm._TABLES["a4w4_mxscale_bpreshuffle_tuned_gemm"]
    assert gemm_op_common._has_tuned_rows(every, str(table), 64, 512, {}, "gfx950", 256)
    assert not gemm_op_common._has_tuned_rows(
        bf16, str(tmp_path / "none.csv"), 1, 1, {}, "gfx950", 256
    )


_GEMM = "aiter.aot.flydsl.gemm"


@pytest.fixture
def shape_env(tmp_path, monkeypatch):
    """A shape warm-up whose replay process is recorded instead of started,
    on gfx950 with 256 CUs, an empty cache directory and a tuned table that
    has rows of the shapes (64, 128) and (64, 256)."""
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    table = tmp_path / "a8w8_bpreshuffle_tuned_gemm.csv"
    rows = [f"gfx950,256,{m},64,{k},flydsl" for m, k in ((1, 128), (8, 128), (1, 256))]
    table.write_text("\n".join(["gfx,cu_num,M,N,K,libtype", *rows]) + "\n")
    state = SimpleNamespace(table=str(table), commands=[], returncode=0, path=table)

    def run(command, env, **kwargs):
        state.commands.append((command, env))
        return SimpleNamespace(returncode=state.returncode)

    # Not the runtime's own tables: naming them merges every one of them.
    monkeypatch.setattr(gemm, "config_env", lambda paths: {"A_TABLE": paths[0]})
    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    for name in (
        "AITER_FLYDSL_AOT_RUNTIME_BUILD",
        "COMPILE_ONLY",
        "AITER_AOT_REPLAY",
        "AITER_FLYDSL_AOT_CACHE",
        "AITER_FLYDSL_AOT_WARM_UP_JOBS",
        "AITER_MAX_JOBS",
        "AITER_FLYDSL_AOT_WARM_UP_SHAPES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(aot_warm_up.ENV, raising=False)  # on by default
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)

    def new_process():
        monkeypatch.setattr(aot_warm_up, "_shapes", {})
        monkeypatch.setattr(aot_warm_up, "_lookups", set())
        gemm_op_common._tuned_shapes.cache_clear()  # it reads a table once
        monkeypatch.setattr(aot_warm_up, "_lookup_errors", set())
        monkeypatch.setattr(gemm_op_common, "_NO_WARM_UP", [])
        monkeypatch.setattr(gemm_op_common, "_AOT_WARM_UP", [])

    new_process()
    state.new_process = new_process
    state.stamps = lambda: set((tmp_path / "aot").rglob("*.done"))
    state.settled = lambda: aot_warm_up._lookups
    return state


def test_a_shape_s_warm_up_replays_its_rows_once_and_stamps_it(shape_env, monkeypatch):
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    warm = lambda **cells: aot_warm_up.warm_up_shape(_GEMM, shape_env.table, **cells)
    assert warm(n=64, k=128) == aot_warm_up.WARMED_UP
    assert warm(n=64, k=128) == aot_warm_up.WARMED_UP  # settled: no second replay
    [(command, env)] = shape_env.commands
    argv = command[command.index(_GEMM) + 1 :]
    assert argv == ["--arch", "gfx950", "--csv", shape_env.table] + [
        "--entries-only",
        "--cu-num",
        "256",
        "--only",
        "k=128",
        "n=64",
    ]
    assert env["GPU_ARCHS"] == "gfx950" and env[aot_warm_up.ENV] == "0"
    # Its lookups read the table its jobs come from.
    assert env["A_TABLE"] == shape_env.table
    # Another process finds the stamp; another shape, another device or an
    # edited table has its own.
    shape_env.new_process()
    assert warm(n=64, k=128) == aot_warm_up.ALREADY_WARMED_UP
    assert len(shape_env.commands) == 1
    warm(n=64, k=256)
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 80)
    shape_env.new_process()
    warm(n=64, k=128)
    assert len(shape_env.commands) == 3
    last = shape_env.commands[-1][0]
    assert last[last.index("--cu-num") + 1] == "80"
    shape_env.path.write_text("gfx,cu_num,M,N,K\ngfx950,256,2,64,128\n")
    shape_env.new_process()
    warm(n=64, k=128)
    assert len(shape_env.commands) == 4


_MEGA = "aiter.aot.flydsl.mega_moe"


def test_an_instance_s_warm_up_replays_its_profile_once(shape_env, monkeypatch):
    """A MegaMoE instance warms its profile up: one replay of the module with
    the instance's options, once per process and profile, stamped for the
    next; another GPU arch has no job."""
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    monkeypatch.setattr(aot_warm_up, "_instances", {})
    monkeypatch.setenv(aot_warm_up.ENV, "1")  # opt-in, as a MoE shape is
    profile = {"world_size": 8, "experts_per_rank": 48, "mtpr": 8192, "quant": "a8w4"}
    warm = lambda **options: aot_warm_up.warm_up_instance(_MEGA, "gfx950", **options)
    assert warm(**profile) == aot_warm_up.WARMED_UP
    assert warm(**profile) == aot_warm_up.WARMED_UP  # settled: no second replay
    [(command, env)] = shape_env.commands
    argv = command[command.index(_MEGA) + 1 :]
    assert argv == ["--arch", "gfx950", "--entries-only", "--cu-num", "256"] + [
        "--experts-per-rank",
        "48",
        "--mtpr",
        "8192",
        "--quant",
        "a8w4",
        "--world-size",
        "8",
    ]
    assert env["GPU_ARCHS"] == "gfx950" and env[aot_warm_up.ENV] == "0"
    monkeypatch.setattr(aot_warm_up, "_instances", {})
    assert warm(**profile) == aot_warm_up.ALREADY_WARMED_UP
    assert warm(**{**profile, "mtpr": 16384}) == aot_warm_up.WARMED_UP
    assert len(shape_env.commands) == 2
    monkeypatch.setattr(aot_warm_up, "_instances", {})
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx942")
    assert warm(**profile) == aot_warm_up.NO_JOB
    monkeypatch.setenv(aot_warm_up.ENV, "0")
    assert warm(**profile) == aot_warm_up.OFF
    assert len(shape_env.commands) == 2


def test_an_instance_s_stamp_holds_its_tables_and_its_directory_is_told_once(
    shape_env, monkeypatch, tmp_path
):
    """The tuned table an instance's host code picks kernels by is in its
    stamp, as a shape's is; and a cache directory that cannot be written
    (one that holds a prebuild) is one warning, not one per profile."""
    import logging

    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(aot_warm_up.ENV, "1")
    table = tmp_path / "tuned_combine.csv"
    table.write_text("device,block_num\nmi355x,128\n")

    def warm(**options):
        monkeypatch.setattr(aot_warm_up, "_instances", {})
        missing = str(tmp_path / "no_such.csv")  # a default table may not exist
        return aot_warm_up.warm_up_instance(
            _MEGA, "gfx950", tables=(str(table), missing), **options
        )

    assert warm(mtpr=8192) == aot_warm_up.WARMED_UP
    assert warm(mtpr=8192) == aot_warm_up.ALREADY_WARMED_UP
    table.write_text("device,block_num\nmi355x,64\n")
    assert warm(mtpr=8192) == aot_warm_up.WARMED_UP
    assert len(shape_env.commands) == 2
    # The tables are the stamp's, not the replay's arguments.
    assert str(table) not in shape_env.commands[-1][0]

    logged = []
    monkeypatch.setattr(
        aot_warm_up.logger, "log", lambda level, message: logged.append(level)
    )
    monkeypatch.setattr(aot_warm_up, "_read_only", set())
    monkeypatch.setattr(aot_warm_up.os, "access", lambda path, mode: False)
    for mtpr in (128, 512):
        assert warm(mtpr=mtpr) == aot_warm_up.SKIPPED
    assert logged == [logging.WARNING, logging.DEBUG]
    assert len(shape_env.commands) == 2


def test_the_mega_moe_replay_takes_the_options_an_instance_names(monkeypatch):
    """An instance's warm-up hands the replay each option it names as
    ``--<option> <value>``: one the replay's command line does not take
    would fail every warm-up. And it warms up whether it routes or not: the
    replay's routed instance requests the kernels of both."""
    import ast

    from aiter.aot.flydsl import mega_moe
    from aiter.ops.flydsl import aot_cache

    path = "aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py"
    tree = ast.parse((_REPO_ROOT / path).read_text())
    [call] = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "warm_up_instance"
    ]
    options = [kw.arg for kw in call.keywords if kw.arg != "tables"]
    assert {"device_name", "mtpr", "quant", "experts_per_rank"} <= set(options)
    [gate] = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and call in ast.walk(node)
    ]
    assert "routed" not in {
        node.id for node in ast.walk(gate.test) if isinstance(node, ast.Name)
    }
    values = {
        "device_name": "AMD Instinct MI350X",
        "quant": "a8w4",
        "act": "silu",
        **dict.fromkeys(("swiglu_limit", "situ_beta", "situ_linear_beta"), "1.0"),
    }
    argv = ["--arch", "gfx950", "--entries-only", "--cu-num", "128"]
    for option in options:
        argv += [f"--{option.replace('_', '-')}", values.get(option, "48")]
    replayed = []
    monkeypatch.setattr(sys, "argv", ["mega_moe", *argv])
    monkeypatch.delenv("AITER_AOT_REPLAY", raising=False)
    # --entries-only sets it for the replay's process: not for the next test.
    monkeypatch.setenv(aot_cache.ENTRIES_ONLY_ENV, "1")
    monkeypatch.setattr(mega_moe, "run", lambda argv: replayed.append(argv) or 0)
    with pytest.raises(SystemExit) as exit_:
        mega_moe.main()
    assert exit_.value.code == 0 and replayed == [argv]


_MEGA_SHARES = """
import json, sys
import torch
from aiter.aot.flydsl import mega_moe
from aiter.aot.flydsl.dry_run import dry_run
from aiter.ops.flydsl import aot_cache

# The smallest production profile: V4.1-Flash EP4 at its decode capacity.
[job] = mega_moe.default_jobs(
    (128,), (96,), quants=("a8w4",), world_size=4, model_dim=5120, inter_dim=2304
)

def requested(routed):
    device = torch.device("cuda", 0)
    with (
        aot_cache.requested_entries() as entries,
        dry_run(mega_moe.ARCH, mega_moe.NUM_CU, name=mega_moe.DEVICE_NAME),
        mega_moe._fake_shmem(device),
    ):
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

        moe = MegaMoEV2(
            rank=0, world_size=job["world_size"], model_dim=job["model_dim"],
            inter_dim=job["inter_dim"],
            experts=job["experts_per_rank"] * job["world_size"], topk=job["topk"],
            quant=job["quant"], max_tok_per_rank=job["mtpr"],
            swiglu_limit=job["swiglu_limit"], act=job["act"],
            situ_beta=job["situ_beta"], situ_linear_beta=job["situ_linear_beta"],
            routed=routed, **mega_moe._weights(job, device),
        )
        moe.preload_aot_bundles()
        moe.quantize(torch.empty((2, job["model_dim"]), dtype=torch.bfloat16, device=device))
    return sorted(entries)

built = []
def kernel(self, key, make_exe, args):  # what a share's worker would build
    built.append((self.name, self._disk_key(key, args)))
    return object()

aot_cache.FlyDSLAotCache._kernel = kernel
shares = []
for share in mega_moe.shared_jobs([job], 3):
    del built[:]
    assert mega_moe.compile_one_config(**share)["compile_time"] is not None
    shares.append(sorted(set(built)))
print("RESULT " + json.dumps(
    {"routed": requested(True), "unrouted": requested(False), "shares": shares}
))
"""


def test_the_shares_of_a_mega_moe_job_build_what_an_instance_requests(tmp_path):
    """The workers of a profile's job build, between them and each entry
    once, every AOT entry an instance of the profile requests when it is
    made and preloaded, routed or not: its preload then builds nothing.
    Named on FakeTensors, with the GPUs hidden; nothing is compiled."""
    pytest.importorskip("flydsl")
    import json

    from aiter.aot.flydsl.common import replay_env
    from aiter.ops.flydsl import aot_cache

    env = replay_env("gfx950", 1)
    env.update(
        {
            "AITER_FLYDSL_AOT_CACHE_DIR": str(tmp_path / "aot"),
            "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "fly"),
            aot_cache.ENTRIES_ONLY_ENV: "1",
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        }
    )
    done = subprocess.run(
        [sys.executable, "-c", _MEGA_SHARES],
        env=env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, done.stdout[-2000:] + done.stderr[-2000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    routed = {tuple(entry) for entry in result["routed"]}
    shares = [{tuple(entry) for entry in share} for share in result["shares"]]
    assert len(routed) > 10 and all(shares)
    assert set().union(*shares) == routed
    assert sum(map(len, shares)) == len(routed)  # each entry in one share
    assert {tuple(entry) for entry in result["unrouted"]} <= routed
    assert not list((tmp_path / "aot").rglob("*.o"))


def test_a_mega_moe_job_is_replayed_in_shares(monkeypatch):
    """A profile's job is replayed by up to MAX_SHARES workers, each building
    its share; a build of every profile splits the worker budget between
    its jobs, down to one worker a job."""
    from aiter.aot.flydsl import mega_moe

    monkeypatch.delenv(mega_moe.SHARES_ENV, raising=False)

    jobs = mega_moe.default_jobs((8192,), (48,), quants=("a8w4",))
    shared = mega_moe.shared_jobs(jobs, 3)
    assert [job["share"] for job in shared] == [(0, 3), (1, 3), (2, 3)]
    assert len({job["kernel_name"] for job in shared}) == 3
    assert mega_moe.shared_jobs(jobs, 1) == jobs
    assert mega_moe.share_count(1, 5) == 5
    assert 1 <= mega_moe.share_count(1) <= mega_moe.MAX_SHARES
    assert mega_moe.share_count(10_000) == 1


@pytest.mark.parametrize("value", [None, "1", "true", "0", " 0 "])
def test_a_shape_is_warmed_up_unless_switched_off(shape_env, monkeypatch, value):
    """No build prebuilds a tuned GEMM table, so its shapes warm up as a
    module does: unless the variable is 0."""
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    if value is not None:
        monkeypatch.setenv(aot_warm_up.ENV, value)
    off = value is not None and value.strip() == "0"
    outcome = aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128)
    assert outcome == ("off" if off else aot_warm_up.WARMED_UP)
    assert len(shape_env.commands) == (0 if off else 1)
    # And the lookups' hook, which asks before it reads anything.
    shape_env.new_process()
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 256)
    assert len(shape_env.commands) == (0 if off else 2)
    assert bool(shape_env.settled()) != off


def test_a_cache_directory_that_cannot_be_written_is_reported_once(
    shape_env, monkeypatch
):
    """Every shape of a process meets it, and a directory that holds a
    prebuild is meant to be read-only: one warning, and no replay."""
    import logging

    from aiter.ops.flydsl import aot_warm_up

    logged = []
    monkeypatch.setattr(
        aot_warm_up.logger, "log", lambda level, message: logged.append(level)
    )
    monkeypatch.setattr(aot_warm_up, "_read_only", set())
    monkeypatch.setattr(aot_warm_up.os, "access", lambda path, mode: False)
    for k in (128, 256):
        outcome = aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=k)
        assert outcome == aot_warm_up.SKIPPED
    assert logged == [logging.WARNING, logging.DEBUG]
    assert not shape_env.commands and not shape_env.stamps()


def test_the_blockscale_replay_calls_the_op_s_body_not_its_routed_op():
    """``gemm_a8w8_blockscale`` is a routed custom op, whose fake runs on the
    dry run's FakeTensors and launches nothing: its rows were [UNREACHED],
    and its table was left out of the warm-up. The replay calls the body."""
    import inspect

    from aiter import plugin
    from aiter.aot.flydsl import gemm
    from aiter.ops import gemm_op_a8w8

    native = gemm_op_a8w8._gemm_a8w8_blockscale_native
    routed = gemm_op_a8w8.gemm_a8w8_blockscale
    assert inspect.isfunction(native) and not hasattr(native, "__aiter_plugin_op__")
    assert routed.__aiter_plugin_op__.name == "gemm_a8w8_blockscale"
    # One contract: the body takes what the routed op takes.
    contract = plugin._routed_ops["gemm_a8w8_blockscale"].contract
    assert str(inspect.signature(native)) == str(contract)
    assert "_gemm_a8w8_blockscale_native(" in inspect.getsource(gemm._a8w8_blockscale)
    # No table is left out of the warm-up any more: the switch is gone.
    assert not hasattr(gemm.TABLES[0], "warm_up")


def test_a_batched_shape_warms_up_for_rows_of_any_backend(shape_env, tmp_path):
    """The batched table's fused-quant entry runs FlyDSL at every row, so a
    shape whose rows are all OPUS ones still has jobs to replay."""
    from aiter.ops import gemm_op_common

    table = tmp_path / "batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv"
    table.write_text(
        "gfx,cu_num,b,m,n,k,w_scale_block,libtype\n"
        "gfx950,256,8,1,64,128,32x32,opus\n"
        "gfx950,256,8,4,64,128,32x32,flydsl\n"
        "gfx950,256,8,1,64,256,128x128,opus\n"
    )
    hook = gemm_op_common.warm_up_tuned_shape
    hook(str(table), 64, 256, "gfx950", 256, b=8, w_scale_block="128x128")
    hook(str(table), 64, 128, "gfx950", 256, b=8, w_scale_block="32x32")
    assert len(shape_env.commands) == 2
    argv = shape_env.commands[0][0]
    assert argv[argv.index("--only") + 1 :] == [
        "b=8",
        "k=256",
        "n=64",
        "w_scale_block=128x128",
    ]
    # Another batch count or scale block is another shape, with no row.
    hook(str(table), 64, 256, "gfx950", 256, b=4, w_scale_block="128x128")
    hook(str(table), 64, 256, "gfx950", 256, b=8, w_scale_block="32x32")
    assert len(shape_env.commands) == 2


@pytest.mark.parametrize(
    "cpus, env, workers",
    [
        (224, {}, 64),  # half of the CPUs, and no more than 64
        (16, {}, 8),
        (1, {}, 1),
        (224, {"AITER_FLYDSL_AOT_WARM_UP_JOBS": "100"}, 100),  # asked for
        (224, {"AITER_MAX_JOBS": "8"}, 8),  # the host's bound
        (224, {"AITER_FLYDSL_AOT_WARM_UP_JOBS": "100", "AITER_MAX_JOBS": "8"}, 8),
        (224, {"AITER_MAX_JOBS": "200"}, 64),  # a bound, not a request
        (224, {"AITER_FLYDSL_AOT_WARM_UP_JOBS": "many"}, 64),
    ],
)
def test_a_shape_s_replay_takes_few_workers(shape_env, monkeypatch, cpus, env, workers):
    """Not a build's budget: it runs beside the process that waits for it."""
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: range(cpus))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert aot_warm_up._workers() == workers
    aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128)
    [(_, child_env)] = shape_env.commands
    assert child_env["AITER_MAX_JOBS"] == str(workers)


def test_a_failed_shape_is_not_replayed_again_at_once(shape_env):
    from aiter.ops.flydsl import aot_warm_up

    shape_env.returncode = 1
    assert aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128) == "failed"
    shape_env.new_process()
    shape_env.returncode = 0
    assert aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128) == "failed"
    assert len(shape_env.commands) == 1 and not shape_env.stamps()


def test_a_process_that_waits_goes_on_once_its_shape_is_stamped(shape_env, monkeypatch):
    """Not once every replay queued before it has run: another process holds
    the lock for another shape's replay while this one's stamp appears."""
    import fcntl
    import time

    from aiter.ops.flydsl import aot_warm_up

    warm = lambda **cells: aot_warm_up.warm_up_shape(_GEMM, shape_env.table, **cells)
    warm(n=64, k=256)  # makes the lock file
    before = shape_env.stamps()
    warm(n=64, k=128)
    [stamp] = shape_env.stamps() - before
    text = stamp.read_text()
    stamp.unlink()
    shape_env.new_process()
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stamp.write_text(text)  # the other process's replay of it ended
        assert len(waits) < 10, "the waiting process did not see the stamp"

    clock = SimpleNamespace(sleep=sleep, monotonic=time.monotonic, time=time.time)
    monkeypatch.setattr(aot_warm_up, "time", clock)  # not the global time.sleep
    with open(stamp.parent / "warm_up.lock", "a") as held:  # another process
        fcntl.flock(held, fcntl.LOCK_EX)
        assert warm(n=64, k=128) == aot_warm_up.ALREADY_WARMED_UP
    assert len(waits) == 3 and len(shape_env.commands) == 2  # no replay of its own


def test_a_lookup_warms_up_its_own_shape_only(shape_env):
    """Not the table: the runtime reads the merged table of every model,
    most of whose shapes a process never meets."""
    import torch

    from aiter.ops import gemm_op_common

    table = shape_env.table
    shape = {"bias": False, "dtype": "torch.bfloat16", "outdtype": torch.bfloat16}
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)  # every M asks
    [(command, _)] = shape_env.commands
    assert command[command.index("--only") + 1 :] == [
        "bias=False",
        "dtype=torch.bfloat16",
        "k=128",
        "n=64",
        "outdtype=torch.bfloat16",
    ]
    # Another shape of the table, or another value of a key column, is its own.
    gemm_op_common.warm_up_tuned_shape(table, 64, 256, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **{**shape, "bias": True})
    assert len(shape_env.commands) == 3
    # And a later process finds each one's stamp.
    shape_env.new_process()
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 256, **shape)
    assert len(shape_env.commands) == 3


def test_a_compile_only_lookup_leaves_the_shape_for_later(shape_env, monkeypatch):
    from aiter.ops import gemm_op_common

    monkeypatch.setenv("COMPILE_ONLY", "1")
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
    assert not shape_env.commands and not shape_env.settled()
    monkeypatch.delenv("COMPILE_ONLY")
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
    assert len(shape_env.commands) == 1


def test_only_a_shape_a_replay_can_build_starts_one(shape_env, tmp_path):
    from aiter.ops import gemm_op_common

    rows = "gfx,cu_num,M,N,K,libtype\ngfx950,256,1,64,128,flydsl\n"
    other = tmp_path / "a8w8_tuned_gemm.csv"  # the CK table: no FlyDSL replay
    other.write_text(rows)
    gemm_op_common.warm_up_tuned_shape(str(other), 64, 128)
    # A shape the table has no row of: its first launch builds the
    # heuristic's kernel, a replay process would only select no job.
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 999)
    # And a lookup for another device than the one entries are filed under.
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128, "gfx942", 80)
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128, "gfx950", 128)
    assert not shape_env.commands
    assert len(shape_env.settled()) == 4  # each settled, none asked again
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128, "gfx950", 256)
    assert len(shape_env.commands) == 1
    # The blockscale table, whose replay reaches its kernels through the
    # op's body (its entry is a routed custom op), warms up as the others.
    blockscale = tmp_path / "a8w8_blockscale_tuned_gemm.csv"
    blockscale.write_text(rows)
    gemm_op_common.warm_up_tuned_shape(str(blockscale), 64, 128)
    assert len(shape_env.commands) == 2


def test_a_lookup_that_finds_the_warm_up_off_asks_again(shape_env, monkeypatch):
    """A tuner turns the builds off after aiter is imported, and on again."""
    from aiter.ops import gemm_op_common

    monkeypatch.setenv("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0")
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128) is False
    assert not shape_env.commands and not shape_env.settled()
    monkeypatch.delenv("AITER_FLYDSL_AOT_RUNTIME_BUILD")
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128) is True
    assert len(shape_env.commands) == 1


def test_a_batched_launch_asks_for_its_shape_once(shape_env, monkeypatch):
    """The batched entries look their row up at every launch: a settled shape
    costs them a set lookup, and one that is off for now is asked again."""
    from aiter.ops import batched_gemm_op_a8w8 as ops

    asked = []
    settled = [False]

    def hook(tuned_file, n, k, gfx, cu_num, **cells):
        asked.append((n, k, gfx, cu_num, cells))
        return settled[0]

    monkeypatch.setattr(ops, "warm_up_tuned_shape", hook)
    monkeypatch.setattr(ops, "_mxscale_bmm_tuned_path", lambda bpreshuffle: "a.csv")
    monkeypatch.setattr(ops, "_WARMED_BPRESHUFFLE_SHAPES", set())
    monkeypatch.setattr(ops, "_OPEN_BPRESHUFFLE_SHAPES", {})
    monkeypatch.setattr(ops, "_ASK_AGAIN_AFTER", 2)
    shape = (8, 64, 128, "32x32", "gfx950", 256)
    # Left open (the warm-up is off for now): asked again, but not at every
    # launch, which would pay for the hook each time.
    for _ in range(4):
        ops._warm_up_bpreshuffle_shape(*shape)
    assert len(asked) == 2
    settled[0] = True
    for _ in range(6):
        ops._warm_up_bpreshuffle_shape(*shape)
    assert len(asked) == 3 and not ops._OPEN_BPRESHUFFLE_SHAPES
    assert asked[0] == (64, 128, "gfx950", 256, {"b": 8, "w_scale_block": "32x32"})


@pytest.mark.parametrize(
    "cells",
    [
        {},
        {"q_dtype_w": "torch.float8_e4m3fn"},
        {"q_dtype_w": "torch.int8"},
    ],
)
@pytest.mark.parametrize("gfx, cu", [("gfx950", 256), ("gfx950", 128), ("gfx942", 80)])
@pytest.mark.parametrize("n, k", [(64, 128), (64, 256), (64, 512), (64, 999)])
def test_a_replay_is_started_for_what_it_will_select(tmp_path, n, k, gfx, cu, cells):
    """The lookup's check and the replay's own selection (its jobs of the
    arch, ``--cu-num`` and ``--only``) agree: else a lookup waits for a
    replay that builds nothing, or a shape is never warmed up."""
    from aiter.aot.flydsl import gemm
    from aiter.jit.utils.build_targets import base_gfx_arch
    from aiter.ops import gemm_op_common

    table = tmp_path / "a8w8_bpreshuffle_tuned_gemm.csv"
    head = "gfx,cu_num,M,N,K,q_dtype_w,libtype,kernelName"
    rows = [
        "gfx950,256,1,64,128,torch.float8_e4m3fn,flydsl,flydsl_a",
        "gfx950,,8,64,256,torch.float8_e4m3fn,flydsl,flydsl_b",  # no CU count: 256
        "gfx950,256,1,64,512,torch.float8_e4m3fn,ck,ck_c",  # another backend's
        "gfx942,80,1,64,128,torch.float8_e4m3fnuz,flydsl,flydsl_d",
        "gfx950,128,1,64,128,torch.int8,flydsl,flydsl_e",
    ]
    table.write_text("\n".join([head, *rows]) + "\n")
    gemm_op_common._tuned_shapes.cache_clear()
    only = [f"n={n}", f"k={k}", *(f"{c}={v}" for c, v in cells.items())]
    selected = [
        job
        for job in replay._only(gemm.parse_csv(str(table)), only)
        if job["cu_num"] == cu and base_gfx_arch(job["gfx"]) == base_gfx_arch(gfx)
    ]
    bpreshuffle = gemm._TABLES["a8w8_bpreshuffle_tuned_gemm"]
    checked = gemm_op_common._has_tuned_rows(
        bpreshuffle, str(table), n, k, cells, gfx, cu
    )
    assert checked == bool(selected)


def test_a_replay_asked_for_a_shape_it_has_no_job_of_says_so(monkeypatch, capsys):
    module = SimpleNamespace(
        DEFAULT_CSVS=[],
        LABEL="T",
        collect_jobs=lambda paths, args: [
            {"kernel_name": "a", "gfx": "gfx950", "n": 1}
        ],
    )
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(sys, "argv", ["replay", "--arch", "gfx950", "--only", "n=7"])
    with pytest.raises(SystemExit) as exited:
        replay.main("a_module", "a replay")
    assert exited.value.code == 0
    assert "no job has n=7" in capsys.readouterr().out


def test_reaching_the_gpu_while_identifying_fails_that_size_alone(monkeypatch):
    """A gap of the dry run: not another backend's call, and not the end of
    the worker's other jobs."""
    from aiter.aot.flydsl.dry_run import GpuRuntimeReached

    def replay_at(job):
        if job["m"] == 1:
            raise GpuRuntimeReached("a launch reached HIP")

    module = SimpleNamespace(
        replay=replay_at,
        AOT_ARCH_DEFAULT="gfx950",
        describe=lambda job: f"M={job['m']}",
        REFUSALS=(),
    )
    monkeypatch.setattr(replay, "_in_other_backend", lambda error: True)
    monkeypatch.setattr(
        replay, "replay_job", lambda *a, **k: ({"compile_time": 0.0}, frozenset())
    )
    monkeypatch.setattr(replay.importlib, "import_module", lambda name: module)
    job = {"kernel_name": "launch", "gfx": "gfx950", "cu_num": 256, "m": 64, "m_low": 1}
    outcome = replay._replay_batch("a_module", [job], "launch", entries_only=True)
    [probe] = outcome["probes"]
    assert (
        probe["compile_time"] is None and "GpuRuntimeReached" in probe["unidentified"]
    )
    assert len(outcome["results"]) == 1


def test_the_lookup_hooks_pass_the_cells_their_tables_have():
    """A misspelt cell would match every row (``cell_matches`` keeps a job
    without it): the shape would be warmed up with its table's others."""
    import ast

    from aiter.aot.flydsl import gemm

    known = {key for table in gemm.TABLES for key in table.keys} | {"gfx", "cu_num"}
    calls = 0
    for path in (
        "aiter/ops/gemm_op_a8w8.py",
        "aiter/ops/gemm_op_a4w4.py",
        "aiter/ops/batched_gemm_op_a8w8.py",
        "aiter/tuned_gemm.py",
    ):
        for node in ast.walk(ast.parse((_REPO_ROOT / path).read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "warm_up_tuned_shape"
            ):
                calls += 1
                assert {kw.arg for kw in node.keywords} <= known, (path, node.lineno)
    assert calls == 8


def test_an_error_in_the_hook_stays_out_of_the_lookup(shape_env, monkeypatch):
    from aiter.ops import gemm_op_common

    def broken(*args):
        raise RuntimeError("the table could not be read")

    warned = []
    monkeypatch.setattr(gemm_op_common, "_has_tuned_rows", broken)
    monkeypatch.setattr(gemm_op_common.logger, "warning", warned.append)
    # Settled all the same: the lookups go on, and do not ask again.
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128) is True
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 256) is True
    assert not shape_env.commands and len(shape_env.settled()) == 2
    # Said once for the table, not at every shape of it.
    assert len(warned) == 1 and "the table could not be read" in warned[0]


def test_a_process_that_waits_goes_on_once_another_s_replay_failed(
    shape_env, monkeypatch
):
    import fcntl
    import time

    from aiter.ops.flydsl import aot_warm_up

    warm = lambda **cells: aot_warm_up.warm_up_shape(_GEMM, shape_env.table, **cells)
    warm(n=64, k=256)  # makes the lock file
    before = shape_env.stamps()
    warm(n=64, k=128)
    [stamp] = shape_env.stamps() - before
    stamp.unlink()
    shape_env.new_process()
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:  # the other process's replay of it failed
            stamp.with_suffix(".failed").write_text("1 another rank's try\n")
        assert len(waits) < 10, "the waiting process did not see the failure"

    clock = SimpleNamespace(sleep=sleep, monotonic=time.monotonic, time=time.time)
    monkeypatch.setattr(aot_warm_up, "time", clock)
    with open(stamp.parent / "warm_up.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert warm(n=64, k=128) == aot_warm_up.FAILED
    assert len(waits) == 2 and len(shape_env.commands) == 2  # no replay of its own


def test_two_threads_that_meet_a_shape_run_one_replay(shape_env, monkeypatch):
    import threading
    import time

    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    def run(command, env, **kwargs):
        shape_env.commands.append((command, env))
        time.sleep(0.3)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)
    threads = [
        threading.Thread(
            target=gemm_op_common.warm_up_tuned_shape, args=(shape_env.table, 64, 128)
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(shape_env.commands) == 1


@pytest.mark.parametrize(
    "reason",
    [
        "RuntimeError: gemm_a8w8_blockscale_abpreshuffle: no FlyDSL config for M=3, N=64, K=128",
        "AssertionError: no solution for M=1 N=64 K=128 dtype=bf16 bpreshuffle=True",
        (
            "ValueError: OPUS kid 12 does not support Y.dtype=torch.float16; "
            "expected torch.bfloat16"
        ),
    ],
)
def test_the_gemm_refusals_match_an_error_with_its_sizes_masked_too(reason):
    """A warm-up identifies the sizes below a row by the entries they request
    (``replay._entry_identifier``), which masks the numbers of an error
    before ``_unidentified`` compares it: a limit of the runtime must not
    fail the warm-up there. The last one is met only by a warm-up, which also
    visits the sizes that rows of other backends serve: an OPUS row writes
    BF16 only, and a blockscale replay asks for FP16 too."""
    import re

    from aiter.aot.flydsl import gemm

    assert replay._refused(gemm, reason)
    assert replay._refused(gemm, re.sub(r"\d+", "N", reason))
    assert not replay._refused(gemm, "ValueError: OPUS kid 12 is unknown")


def test_a_table_warmed_up_at_once_starts_no_replay_for_its_shapes(shape_env):
    """A shape's replay is a process that imports aiter: a server warms its
    tables up while it starts, in one replay each, and the lookups of a
    table warmed up so find its stamp."""
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    outcomes = aot_warm_up.warm_up_tuned_tables([shape_env.table])
    assert outcomes == {shape_env.table: aot_warm_up.WARMED_UP}
    [(command, _env)] = shape_env.commands
    argv = command[command.index(_GEMM) + 1 :]
    assert argv == ["--arch", "gfx950", "--csv", shape_env.table] + [
        "--entries-only",
        "--cu-num",
        "256",
    ]
    for process in range(2):  # this process, and one started later
        gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
        gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 256)
        warmed = aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128)
        assert warmed == aot_warm_up.ALREADY_WARMED_UP
        assert len(shape_env.commands) == 1
        shape_env.new_process()
    assert aot_warm_up.warm_up_tuned_tables([shape_env.table]) == {
        shape_env.table: aot_warm_up.ALREADY_WARMED_UP
    }
    # An edited table has another stamp: its shapes warm up on their own.
    shape_env.path.write_text("gfx,cu_num,M,N,K,libtype\ngfx950,256,2,64,128,flydsl\n")
    shape_env.new_process()
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
    assert len(shape_env.commands) == 2
    assert "--only" in shape_env.commands[-1][0]


def test_a_table_whose_replay_failed_leaves_its_shapes_to_warm_up(shape_env):
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    shape_env.returncode = 1
    outcomes = aot_warm_up.warm_up_tuned_tables([shape_env.table])
    assert outcomes == {shape_env.table: aot_warm_up.FAILED}
    shape_env.returncode = 0
    gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128)
    assert len(shape_env.commands) == 2 and "--only" in shape_env.commands[-1][0]


def test_a_named_table_must_exist_and_one_with_no_row_starts_no_replay(
    shape_env, tmp_path
):
    from aiter.ops.flydsl import aot_warm_up

    missing = str(tmp_path / "a8w8_bpreshuffle_tuned_gemm_typo.csv")
    other = tmp_path / "bf16_tuned_gemm.csv"  # tuned for another device only
    other.write_text("gfx,cu_num,M,N,K,libtype\ngfx942,80,1,64,128,flydsl\n")
    outcomes = aot_warm_up.warm_up_tuned_tables([missing, str(other)])
    assert outcomes == {missing: aot_warm_up.SKIPPED, str(other): aot_warm_up.NO_JOB}
    assert not shape_env.commands


def test_a_shape_that_waited_for_its_table_s_replay_runs_none(shape_env, monkeypatch):
    """Another rank warms the whole table up while this one waits for the
    lock: its shape is built by then."""
    import contextlib

    from aiter.ops.flydsl import aot_warm_up

    @contextlib.contextmanager
    def lock_after_the_table_s_replay(path, ran=None):
        table = aot_warm_up._stamp(
            _GEMM, (shape_env.table,), ["gfx950", "cu_num=256"], False
        )
        table.write_text("the table's replay\n")
        assert ran()  # what ends the wait
        yield True

    monkeypatch.setattr(aot_warm_up, "_replay_lock", lock_after_the_table_s_replay)
    outcome = aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128)
    assert outcome == aot_warm_up.ALREADY_WARMED_UP and not shape_env.commands


def test_the_shapes_switch_leaves_the_other_warm_ups_on(shape_env, monkeypatch):
    """For an image whose build prebuilt the tuned tables: its shapes need
    no replay, the ops no build prebuilds still do."""
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv(aot_warm_up.SHAPES_ENV, "0")
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128) is False
    assert aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128) == "off"
    assert not shape_env.commands
    assert aot_warm_up.enabled() and not aot_warm_up.shapes_enabled()
    # A table that is asked for by name is warmed up all the same.
    aot_warm_up.warm_up_tuned_tables([shape_env.table])
    assert len(shape_env.commands) == 1


def test_a_table_that_changed_while_its_replay_ran_is_not_stamped(shape_env):
    """The runtime's merged tables are files another aiter process may write
    again: a stamp must not vouch for rows the replay did not read."""
    from aiter.ops.flydsl import aot_warm_up

    run = aot_warm_up.subprocess.run

    def run_and_edit(command, env, **kwargs):
        shape_env.path.write_text(
            "gfx,cu_num,M,N,K,libtype\ngfx950,256,2,64,128,flydsl\n"
        )
        return run(command, env, **kwargs)

    aot_warm_up.subprocess.run = run_and_edit
    try:
        outcome = aot_warm_up.warm_up_shape(_GEMM, shape_env.table, n=64, k=128)
    finally:
        aot_warm_up.subprocess.run = run
    assert outcome == aot_warm_up.WARMED_UP and not shape_env.stamps()


def test_an_install_without_flydsl_warms_nothing_up_and_says_nothing(
    shape_env, monkeypatch
):
    import builtins

    from aiter.ops import gemm_op_common

    real_import = builtins.__import__

    def no_flydsl(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 1 and name == "flydsl":
            raise ModuleNotFoundError("No module named 'flydsl'")
        return real_import(name, globals, locals, fromlist, level)

    warned = []
    monkeypatch.setattr(gemm_op_common.logger, "warning", warned.append)
    monkeypatch.setattr(builtins, "__import__", no_flydsl)
    assert gemm_op_common.warm_up_tuned_shape(shape_env.table, 64, 128) is True
    assert not warned and not shape_env.commands


# --- The warm-up of a tuned fused-MoE shape (aiter.ops.flydsl.moe_warm_up) ---

_MOE = "aiter.aot.flydsl.moe"
_MOE_COLUMNS = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,kernelName1,kernelName2"
)
_MOE_SHAPE = {
    "model_dim": 4096,
    "inter_dim": 1024,
    "expert": 64,
    "topk": 8,
    "dtype": torch.bfloat16,
    "q_dtype_w": "torch.float8_e4m3fn",
    "q_type": "QuantType.per_1x128",
    "use_g1u1": True,
    "doweight_stage1": False,
}


def _moe_row(gfx="gfx950", cu_num=256, token=16, kernel1="flydsl_moe1", **cells):
    row = {
        "model_dim": 4096,
        "inter_dim": 1024,
        "expert": 64,
        "topk": 8,
        "dtype": "torch.bfloat16",
        "q_dtype_a": "torch.float8_e4m3fn",
        "q_dtype_w": "torch.float8_e4m3fn",
        "q_type": "QuantType.per_1x128",
        "use_g1u1": 1,
        "doweight_stage1": 0,
        **cells,
    }
    return (
        f"{gfx},{cu_num},{token},{row['model_dim']},{row['inter_dim']},"
        f"{row['expert']},{row['topk']},ActivationType.Silu,{row['dtype']},"
        f"{row['q_dtype_a']},{row['q_dtype_w']},{row['q_type']},{row['use_g1u1']},"
        f"{row['doweight_stage1']},{kernel1},flydsl_moe2"
    )


@pytest.fixture
def moe_shape_env(shape_env, tmp_path, monkeypatch):
    """``shape_env`` with ``moe_table``, which writes a tuned MoE table of the
    given rows, and with the switch a MoE lookup's warm-up is off without."""
    from aiter.ops.flydsl import aot_warm_up, moe_warm_up

    monkeypatch.setenv(aot_warm_up.ENV, "1")

    def moe_table(*rows, name="tuned_fmoe.csv"):
        path = tmp_path / name
        path.write_text("\n".join([_MOE_COLUMNS, *rows]) + "\n")
        moe_warm_up._table_rows.cache_clear()  # it reads a table once
        return str(path)

    shape_env.moe_table = moe_table
    return shape_env


def test_a_moe_replay_selects_the_rows_of_a_shape_and_a_device(moe_shape_env):
    from aiter.aot.flydsl import moe

    table = moe_shape_env.moe_table(
        _moe_row(token=16),
        _moe_row(token=64),
        _moe_row(token=16, inter_dim=2048),
        _moe_row(token=16, cu_num=80, gfx="gfx942"),
        _moe_row(token=16, cu_num=304),
        _moe_row(token=16, expert=""),  # a blank cell serves every value
        _moe_row(token=16, use_g1u1="True", dtype="torch.float16"),
        # No FlyDSL kernel.
        _moe_row(token=32, kernel1="moe_ck2stages").replace("flydsl_moe2", "ck2"),
    )
    jobs = moe.parse_csv(table, edges=False)
    cells = {key: str(value) for key, value in _MOE_SHAPE.items()}
    kept = moe.arch_jobs(jobs, "gfx950", 256, cells)
    assert {(job["token"], job["expert"]) for job in kept} == {
        ("16", "64"),
        ("64", "64"),
        ("16", ""),
    }
    # The cells compare as the lookups key them: number, name, flag.
    assert moe.arch_jobs(
        jobs, "gfx950", 256, {"use_g1u1": "1.0", "dtype": "bfloat16"}
    ) == [
        job
        for job in moe.arch_jobs(jobs, "gfx950", 256)
        if job["dtype"] != "torch.float16"
    ]
    assert not moe.arch_jobs(jobs, "gfx950", 256, {"doweight_stage1": "True"})
    assert {job["cu_num"] for job in moe.arch_jobs(jobs, "gfx950")} == {"256", "304"}
    assert {job["gfx"] for job in moe.arch_jobs(jobs, "gfx942", 80)} == {"gfx942"}
    with pytest.raises(ValueError, match="no shape cell of a MoE row: token"):
        moe.arch_jobs(jobs, "gfx950", 256, {"token": "16"})
    for bad in ("token=16", "model_dim"):
        with pytest.raises(ValueError, match="--only takes KEY=VALUE"):
            moe.shape_cells([bad])


def test_a_moe_shape_s_replay_spreads_its_variants_over_the_workers(monkeypatch):
    from aiter.aot.flydsl import moe

    jobs = [
        {**dict.fromkeys(moe._ROW_KEY, "x"), "token": str(token), "v": v, "m": m}
        for token in (16, 32)
        for v in range(6)
        for m in (token // 2 + 1, token)
    ]
    monkeypatch.setattr(moe, "get_max_workers", lambda n: min(n, 4))
    assert [len(batch) for batch in moe._batches(jobs)] == [12, 12]  # a build's
    batches = moe._batches(jobs, spread=True)
    assert [len(batch) for batch in batches] == [6, 6, 6, 6]
    for batch in batches:  # both token counts of a variant stay together
        assert all(a["v"] == b["v"] for a, b in zip(batch[::2], batch[1::2]))
    monkeypatch.setattr(moe, "get_max_workers", lambda n: n)
    assert {len(batch) for batch in moe._batches(jobs, spread=True)} == {2}


def test_a_moe_shape_s_replay_makes_its_callers_calls_at_every_token_count(
    moe_shape_env, monkeypatch
):
    """A tuned row's job pins the row's activation dtype; a caller leaves it
    to the runtime, which then may find no row (a token count the shape is
    not tuned for, a row of another dtype or backend) and launch kernels no
    tuned job names. The shape's replay makes each caller's calls at every
    token count a lookup keys on, the dtype unpinned."""
    from aiter.aot.flydsl import moe

    assert moe._lookup_tokens() == [2**bit for bit in range(16)] + [131072]
    other = {"q_dtype_a": "torch.bfloat16"}
    table = moe_shape_env.moe_table(
        _moe_row(token=16),
        _moe_row(token=64),
        # The rows of another activation dtype are another caller's.
        _moe_row(token=64, **other),
        _moe_row(token=256, **other),
        # No FlyDSL kernel: a token count without a job, like one without a row.
        _moe_row(token=32, kernel1="moe_ck2stages").replace("flydsl_moe2", "ck2"),
        _moe_row(token=16, inter_dim=2048),  # another shape
    )
    cells = {key: str(value) for key, value in _MOE_SHAPE.items()}
    tuned = moe.arch_jobs(moe.parse_csv(table), "gfx950", 256, cells)
    added = moe.default_caller_jobs(tuned)
    assert all(job["default_caller"] and job["inter_dim"] == "1024" for job in added)
    callers = {job["q_dtype_a"] for job in added}
    assert callers == {job["q_dtype_a"] for job in tuned} and len(callers) == 2
    for caller in callers:  # every token count, also one a row of it holds
        of_caller = [job for job in added if job["q_dtype_a"] == caller]
        assert {int(job["token"]) for job in of_caller} == set(moe._lookup_tokens())
        # As a tuned row is: both ends of a bucket; every variant of its rows.

        def by_token(token, of_caller=of_caller):
            return {
                (job["local_tokens"], job["gate_mode"], job["m"])
                for job in of_caller
                if job["token"] == token
            }

        assert {m for *_, m in by_token("32768")} == {16385, 32768}
        assert {m for *_, m in by_token("131072")} == {131072}
        assert {v[:2] for v in by_token("8")} == {
            (job["local_tokens"], job["gate_mode"])
            for job in tuned
            if job["q_dtype_a"] == caller
        }
    # Not for a shared-expert row, whose lookup keys on other cells.
    assert not moe.default_caller_jobs([{**tuned[0], "shared_expert_id": "0"}])

    # The lookup's activation names the caller: its own rows' callers, or,
    # for a shape with no row of it, every caller with that activation (the
    # runtime serves it with the rows of another).
    silu = moe.default_caller_jobs(tuned, activation="Silu")
    assert silu == added
    swiglu = moe.default_caller_jobs(tuned, activation="Swiglu")
    assert len(swiglu) == len(added)
    assert {job["act_type"] for job in swiglu} == {"Swiglu"}
    # It selects no row, and --only takes it.
    with_caller = {**cells, "act_type": "Swiglu"}
    assert moe.arch_jobs(moe.parse_csv(table), "gfx950", 256, with_caller) == tuned
    assert moe.shape_cells(["act_type=Swiglu"]) == {"act_type": "Swiglu"}

    # The activation dtype is the runtime's to choose for such a call.
    calls = []
    import aiter.fused_moe as legacy

    monkeypatch.setattr(moe, "_caller_inputs", lambda job: {})
    monkeypatch.setattr(
        legacy, "_fused_moe_impl", lambda **kw: calls.append(kw["quant_dtype_a"])
    )
    moe._replay(tuned[0])
    moe._replay(added[0])
    assert calls[0] is not None and calls[1] is None


@pytest.mark.parametrize("check", [False, True])
def test_a_default_caller_the_runtime_does_not_serve_fails_no_replay(
    monkeypatch, check
):
    """No row says that a default caller's call is served: one the runtime
    refuses is listed, also inside a bucket and under --check; so is one
    that raises (a ValueError for choices the runtime does not take
    together), but not under --check, where it may be a missing entry."""
    from aiter.aot.flydsl import moe

    def replay_recorded(job):
        result = {"shape": "a call", "compile_arch": "gfx950", "compile_time": 1.0}
        if job["m"] == 4:
            return {**result, "compile_time": None, "error": "ValueError: no"}, None
        if job["m"] in (2, 6):
            refused = {**result, "compile_time": 0.0, "unsupported": "too many tokens"}
            return refused, frozenset()
        return result, frozenset({job["m"]})

    monkeypatch.setattr(moe, "_replay_recorded", replay_recorded)
    if check:
        monkeypatch.setenv("FLYDSL_RUNTIME_RUN_ONLY", "1")
    else:
        monkeypatch.delenv("FLYDSL_RUNTIME_RUN_ONLY", raising=False)
    job = {"default_caller": True, "primary": True, "token": "8"}
    outcome = moe._replay_batch([{**job, "m": m} for m in (1, 2, 4)], "k")
    times = [r["compile_time"] for r in outcome["results"]]
    assert times == [1.0, 0.0, None if check else 0.0]
    assert [r.get("not_served") for r in outcome["results"]] == [
        None,
        "too many tokens",
        None if check else "ValueError: no",
    ]
    # Bisecting 5..7 meets the refusal at 6, and goes no further.
    outcome = moe._replay_batch([{**job, "m": m} for m in (5, 7)], "k")
    [probe] = outcome["probes"]
    assert (probe["compile_time"], probe["not_served"]) == (0.0, "too many tokens")
    # A tuned row's default caller that is refused everywhere still fails.
    outcome = moe._replay_batch([{"primary": True, "token": "2", "m": 2}], "k")
    assert outcome["results"][0]["compile_time"] is None


def test_a_stamp_holds_the_moe_host_code_and_its_variables(monkeypatch):
    """The MoE lookups pick their kernels in aiter/fused_moe.py and
    aiter/moev2, outside aiter/ops, and under variables no AOT cache
    declares: a stamp made before one changed would say that the kernels the
    host code now picks are built."""
    from aiter.ops.flydsl import aot_warm_up

    sources = aot_warm_up._sources.__wrapped__
    before, names = sources()
    assert sources() == (before, names)
    read_bytes = pathlib.Path.read_bytes
    for changed in ("aiter/fused_moe.py", "aiter/moev2/dispatch/resolver.py"):
        monkeypatch.setattr(
            pathlib.Path,
            "read_bytes",
            lambda path, changed=changed: read_bytes(path)
            + (b"#" if str(path).endswith(changed) else b""),
        )
        assert sources()[0] != before, changed
    monkeypatch.undo()

    # A switch of the host code, also one read through a constant; not the
    # warm-up's own, a table's path or a log level.
    assert {"AITER_FLYDSL_STAGE2_FP8", "AITER_SITUV2_A8W4", "AITER_MOEV2"} <= set(names)

    def stamp_env():
        return dict(aot_warm_up._stamp_env())

    for name in ("AITER_FLYDSL_STAGE2_FP8", "AITER_MOEV2"):
        monkeypatch.setenv(name, "1")
        assert stamp_env()[name] == "1"
    for name in (
        aot_warm_up.ENV,
        aot_warm_up.SHAPES_ENV,
        "AITER_FLYDSL_AOT_CACHE_DIR",
        "AITER_CONFIG_FMOE",
        "AITER_LOG_LEVEL",
        "AITER_MAX_JOBS",
        "HIP_VISIBLE_DEVICES",
    ):
        assert name not in stamp_env(), name


def test_a_moe_lookup_warms_its_shape_up_once(moe_shape_env, monkeypatch):
    from aiter.ops.flydsl import aot_warm_up, moe_warm_up

    table = moe_shape_env.moe_table(_moe_row(token=16), _moe_row(token=64))
    for _token in (16, 64, 16):
        moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **_MOE_SHAPE)
    [(command, env)] = moe_shape_env.commands
    argv = command[command.index(_MOE) + 1 :]
    assert argv[:7] == ["--arch", "gfx950", "--csv", table, "--entries-only"] + [
        "--cu-num",
        "256",
    ]
    assert argv[7] == "--only" and set(argv[8:]) == {
        "model_dim=4096",
        "inter_dim=1024",
        "expert=64",
        "topk=8",
        "dtype=torch.bfloat16",
        "q_dtype_w=torch.float8_e4m3fn",
        "q_type=QuantType.per_1x128",
        "use_g1u1=True",
        "doweight_stage1=False",
    }
    assert env["GPU_ARCHS"] == "gfx950" and env[aot_warm_up.ENV] == "0"
    # What the replay is given selects the rows the hook saw.
    from aiter.aot.flydsl import moe

    cells = moe.shape_cells(argv[8:])
    jobs = moe.arch_jobs(moe.parse_csv(table), "gfx950", 256, cells)
    assert {job["token"] for job in jobs} == {"16", "64"}
    # Another process finds the stamp.
    moe_shape_env.new_process()
    moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **_MOE_SHAPE)
    assert len(moe_shape_env.commands) == 1


@pytest.mark.parametrize("case", ["no flydsl row", "no table", "unreadable rows"])
def test_a_moe_lookup_with_nothing_to_build_starts_no_replay(moe_shape_env, case):
    from aiter.ops.flydsl import moe_warm_up

    table = moe_shape_env.moe_table(
        _moe_row(inter_dim=2048),
        _moe_row(kernel1="moe_ck2stages").replace("flydsl_moe2", "ck_moe2"),
        _moe_row(cu_num=304),
        # Cells that are no number: no lookup finds these rows either.
        _moe_row(token="nan"),
        _moe_row(cu_num="abc"),
        _moe_row().replace(",8,ActivationType", ",nan,ActivationType"),
    )
    if case == "no table":
        table += ".missing"
    moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **_MOE_SHAPE)
    assert not moe_shape_env.commands and len(moe_shape_env.settled()) == 1
    if case == "unreadable rows":
        # They do not keep the table's other shapes from their warm-up.
        shape = {**_MOE_SHAPE, "inter_dim": 2048}
        moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **shape)
        assert len(moe_shape_env.commands) == 1


def test_a_moe_lookup_s_own_values_name_its_rows(moe_shape_env):
    """The lookups pass torch dtypes, enums and flags, not the tables' text."""
    from aiter import QuantType, dtypes
    from aiter.ops.flydsl import moe_warm_up

    table = moe_shape_env.moe_table(
        _moe_row(
            q_dtype_w="torch.float4_e2m1fn_x2",
            q_type="QuantType.per_1x32",
            use_g1u1="1.0",
            cu_num="256.0",
        ),
        _moe_row(cu_num="nan"),  # an unset CU count is no row of this device
    )
    shape = {
        **_MOE_SHAPE,
        "q_dtype_w": dtypes.fp4x2,
        "q_type": QuantType.per_1x32,
        "use_g1u1": 1,
        "doweight_stage1": 0,
    }
    moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **shape)
    # The same shape with its flags as booleans: no second replay.
    shape.update(use_g1u1=True, doweight_stage1=False)
    moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **shape)
    [(command, _env)] = moe_shape_env.commands
    only = command[command.index("--only") + 1 :]
    assert {"q_type=QuantType.per_1x32", "use_g1u1=True"} <= set(only)
    assert "q_dtype_w=torch.float4_e2m1fn_x2" in only
    # No row of the shape with another weight dtype.
    shape["q_dtype_w"] = dtypes.bf16
    moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **shape)
    assert len(moe_shape_env.commands) == 1


def test_a_moe_lookup_names_a_table_only_to_warm_it_up(moe_shape_env, monkeypatch):
    """Naming a runtime table merges its per-model files (and logs it)."""
    from aiter.ops.flydsl import aot_warm_up, moe_warm_up

    table = moe_shape_env.moe_table(_moe_row())
    named = []
    name = lambda: named.append(1) or table
    monkeypatch.delenv(aot_warm_up.ENV)
    moe_warm_up.warm_up_tuned_shape(name, "gfx950", 256, **_MOE_SHAPE)
    monkeypatch.setenv(aot_warm_up.ENV, "1")
    monkeypatch.setenv("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0")  # a tuner
    moe_warm_up.warm_up_tuned_shape(name, "gfx950", 256, **_MOE_SHAPE)
    assert not named
    monkeypatch.delenv("AITER_FLYDSL_AOT_RUNTIME_BUILD")
    moe_warm_up.warm_up_tuned_shape(name, "gfx950", 256, **_MOE_SHAPE)
    [(command, _env)] = moe_shape_env.commands
    assert command[command.index("--csv") + 1] == table


def test_an_entries_only_moe_replay_replays_a_job_for_new_entries(monkeypatch):
    """It names a job's entries first, and replays the job only when this
    worker has not replayed for them all; the M of a bucket are told apart
    by the entries and by the kernels of launches outside the AOT cache."""
    from aiter.aot.flydsl import moe
    from aiter.ops.flydsl import aot_cache

    replays = []
    outcome = {"compile_time": 0.1}

    def compile_one_config(**job):
        naming = aot_cache._requested is not None
        replays.append((job["m"], "names" if naming else "replays"))
        if naming:
            aot_cache._requested.update(job["entries"])
        return dict(job.get("outcome", outcome))

    @contextlib.contextmanager
    def requested_kernels():
        yield {"a jit kernel"}

    monkeypatch.setattr(moe, "compile_one_config", compile_one_config)
    monkeypatch.setattr(moe, "requested_kernels", requested_kernels)
    monkeypatch.setattr(moe, "_REPLAYED_ENTRIES", set())
    monkeypatch.setenv(aot_cache.ENTRIES_ONLY_ENV, "1")
    one, two = ("gemm1", "d1"), ("gemm2", "d2")
    _, kernels = moe._replay_recorded({"m": 9, "entries": {one}})
    assert kernels == frozenset({one, "a jit kernel"})
    moe._replay_recorded({"m": 16, "entries": {one}})  # nothing new: named only
    moe._replay_recorded({"m": 17, "entries": {one, two}})
    assert replays == [(9, "names"), (9, "replays"), (16, "names")] + [
        (17, "names"),
        (17, "replays"),
    ]
    # A job that fails, or one the runtime refuses, leaves its entries to a
    # later job.
    three = ("gemm1", "d3")
    for bad in ({"compile_time": None}, {"compile_time": 0.0, "unsupported": "no"}):
        del replays[:]
        _, kernels = moe._replay_recorded({"m": 33, "entries": {three}, "outcome": bad})
        assert (kernels is None) == (bad["compile_time"] is None)
        assert replays == [(33, "names")] and three not in moe._REPLAYED_ENTRIES
    # A build's replay traces every job and tells them apart by its kernels.
    monkeypatch.delenv(aot_cache.ENTRIES_ONLY_ENV)
    del replays[:]
    _, kernels = moe._replay_recorded({"m": 9, "entries": {one}})
    assert replays == [(9, "replays")] and kernels == frozenset({"a jit kernel"})


def test_the_moe_lookup_hook_takes_the_cells_the_replay_selects_by():
    """The replay refuses a cell it does not know (which would fail every
    warm-up of the lookup), so the hook takes each by name: a misspelt one
    is a TypeError at the call, in any test that reaches it."""
    import inspect

    from aiter.aot.flydsl import moe
    from aiter.ops.flydsl import moe_warm_up

    parameters = inspect.signature(moe_warm_up.warm_up_tuned_shape).parameters
    cells = [n for n, p in parameters.items() if p.kind is p.KEYWORD_ONLY]
    assert cells == [*moe._SHAPE_CELLS, moe._CALLER_CELL]


def test_the_two_stage_lookups_warm_their_shape_up(monkeypatch):
    """Legacy ``get_2stage_cfgs`` and moev2's ``select_row`` name the same
    tables and the same shape, with the values the lookups key on."""
    from moe_dispatch import arch_sim

    import aiter.fused_moe as legacy
    from aiter import ActivationType, QuantType, dtypes
    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.dispatch import resolver, tuned
    from aiter.moev2.migration import a4w4

    seen = []

    def warm_up_tuned_shape(tuned_file, gfx=None, cu_num=None, **cells):
        tuned_file = tuned_file() if callable(tuned_file) else tuned_file
        record = (
            tuned_file,
            gfx,
            cu_num,
            sorted((k, str(v)) for k, v in cells.items()),
        )
        if record not in seen:  # v2 selects a row more than once
            seen.append(record)

    monkeypatch.setattr(legacy, "warm_up_tuned_shape", warm_up_tuned_shape)
    monkeypatch.setattr(resolver, "warm_up_tuned_shape", warm_up_tuned_shape)
    fp4 = (dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2, QuantType.per_1x32, True)
    args = (8192, 8192, 256, 513, 11, *fp4, ActivationType.Silu, False, 0, 0)
    main = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    stage2 = AITER_CONFIGS.AITER_CONFIG_FMOE_STAGE2_FP8_FILE
    with arch_sim.simulated_arch("gfx950"):
        fp8_table = tuned.read_table(stage2, tuned.index_columns(False), False)
        monkeypatch.setattr(legacy, "cfg_2stages_stage2_fp8", (fp8_table[0], {}))
        for switch, tables in (("0", [main]), ("1", [main, stage2])):
            monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", switch)
            del seen[:]
            legacy.get_2stage_cfgs.cache_clear()
            legacy.get_2stage_cfgs.__wrapped__(*args)
            of_legacy = list(seen)
            del seen[:]
            served = a4w4.LOCAL.dispatch_record(args, {}) is not None
            assert [record[0] for record in of_legacy] == tables
            # v2 declines the call without the stage2 FP8 row.
            assert served == (switch == "1") and seen == of_legacy
    shape = {
        "model_dim": 8192,
        "inter_dim": 256,
        "expert": 513,
        "topk": 11,
        "dtype": dtypes.bf16,
        "q_dtype_w": dtypes.fp4x2,
        "q_type": QuantType.per_1x32,
        "use_g1u1": True,
        "doweight_stage1": False,
        "act_type": ActivationType.Silu,  # the caller's: selects no row
    }
    for _file, gfx, cu_num, cells in of_legacy:
        assert (gfx, cu_num) == ("gfx950", 256)
        assert cells == sorted((key, str(value)) for key, value in shape.items())


def test_a_device_s_moe_replay_borrows_the_grouped_rows_it_lacks(moe_shape_env):
    """The grouped lookup takes a row tuned for another CU count where the
    device has none for the token count, and a row without one."""
    from aiter.aot.flydsl import moe

    grouped = {"kernel1": "grouped_gemm_a8w4", "gfx": "gfx1250"}
    table = moe_shape_env.moe_table(
        _moe_row(token=16, cu_num=256, **grouped),
        _moe_row(token=64, cu_num=256, **grouped),
        _moe_row(token=64, cu_num=128, **grouped),
        _moe_row(token=256, cu_num="", **grouped),
        _moe_row(token=16, cu_num=256, gfx="gfx950"),  # two-stage: its own only
    )
    jobs = moe.parse_csv(table, edges=False)

    def tokens(arch, cu):
        selected = moe.arch_jobs(jobs, arch, cu)
        return sorted({(int(job["token"]), job["cu_num"]) for job in selected})

    assert tokens("gfx1250", 128) == [(16, "128"), (64, "128"), (256, "128")]
    assert tokens("gfx1250", 256) == [(16, "256"), (64, "256"), (256, "256")]
    # The row the device has for 64 tokens, not the borrowed one.
    at_64 = [j for j in moe.arch_jobs(jobs, "gfx1250", 128) if j["token"] == "64"]
    assert at_64 == [j for j in jobs if j["token"] == "64" and j["cu_num"] == "128"]
    assert tokens("gfx950", 128) == [] and tokens("gfx950", 256) == [(16, "256")]
    assert len(moe.arch_jobs(jobs, "gfx1250")) == len(at_64) * 4


def test_the_moe_replay_names_its_default_tables_only_when_asked(monkeypatch):
    """The runtime imports it to warm one shape up: naming a table's runtime
    file merges its per-model files."""
    from aiter.aot.flydsl import moe

    assert "DEFAULT_CSVS" not in vars(moe)
    monkeypatch.setattr(moe, "default_csvs", lambda: ["a table"])
    assert moe.DEFAULT_CSVS == ["a table"]


@pytest.mark.parametrize("selected", [False, True])
def test_a_moe_replay_passes_a_selection_on_only_when_it_has_one(
    moe_shape_env, monkeypatch, selected
):
    """A build's replay has none: each arch replays its rows of every CU
    count."""
    from aiter.aot.flydsl import moe

    table = moe_shape_env.moe_table(
        _moe_row(token=16),
        _moe_row(token=16, cu_num=128),
        _moe_row(token=16, cu_num=80, gfx="gfx942"),
        _moe_row(token=16, inter_dim=2048),
    )
    commands = []

    def popen(command, env):
        commands.append((env["GPU_ARCHS"], command[command.index("--csv") + 1 :]))
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.delenv("GPU_ARCHS", raising=False)
    monkeypatch.setattr(moe.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(moe.subprocess, "Popen", popen)
    if not selected:
        assert moe.run([table]) == 0
        assert sorted(commands) == [("gfx942", [table]), ("gfx950", [table])]
        return
    assert moe.run([table], cu_num=256, only=("inter_dim=1024",)) == 0
    tail = [table, "--cu-num", "256", "--only", "inter_dim=1024"]
    assert commands == [("gfx950", tail)]
    # What the arch's process then replays.
    jobs = moe.arch_jobs(moe.parse_csv(table), "gfx950", 256, {"inter_dim": "1024"})
    assert {(job["cu_num"], job["inter_dim"]) for job in jobs} == {("256", "1024")}


def test_a_moe_lookup_is_opt_in_where_a_gemm_one_is_on(moe_shape_env, monkeypatch):
    """A build prebuilds the MoE tables and no GEMM one: the lookups share
    ``warm_up_lookup``, not its default. The shapes' own switch turns off
    both."""
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up, moe_warm_up

    table = moe_shape_env.moe_table(_moe_row())
    moe = lambda: moe_warm_up.warm_up_tuned_shape(table, "gfx950", 256, **_MOE_SHAPE)
    gemm = lambda: gemm_op_common.warm_up_tuned_shape(moe_shape_env.table, 64, 128)
    for value in (None, "true"):
        if value is None:
            monkeypatch.delenv(aot_warm_up.ENV)
        else:
            monkeypatch.setenv(aot_warm_up.ENV, value)
        moe()
        assert not moe_shape_env.commands and not moe_shape_env.settled()
    assert gemm() is True and len(moe_shape_env.commands) == 1
    monkeypatch.setenv(aot_warm_up.ENV, "1")
    monkeypatch.setenv(aot_warm_up.SHAPES_ENV, "0")
    moe()
    assert gemm() is False and len(moe_shape_env.commands) == 1
    monkeypatch.delenv(aot_warm_up.SHAPES_ENV)
    moe()
    assert len(moe_shape_env.commands) == 2
    assert _MOE in moe_shape_env.commands[-1][0]
