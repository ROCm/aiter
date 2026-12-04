"""FlyDSL AOT replay: how it hooks into FlyDSL's launches, which errors at a
size inside a row's range it may report as the runtime refusing that size, and
the command line its per-arch processes get.

These run on CPU: each launch happens inside ``dry_run`` and compiles nothing.
"""

import csv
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


def _run_aot_with(monkeypatch, tmp_path, workers, moe=None, module=None, collect=None):
    """``run_aot`` over stand-in stages; returns what each saw when it ran."""
    import threading
    import time

    from aiter.aot.flydsl import common, mega_moe
    from aiter.aot.flydsl import moe as moe_module

    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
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
        if module_name.endswith(".conv"):
            raise ValueError("bad table")

    seen, error = _run_aot_with(monkeypatch, tmp_path, workers=8, collect=collect)
    # The other stages still ran.
    assert [stage for stage, _, _ in seen] == [
        "moe",
        "mega_moe",
        *(
            name.rsplit(".", 1)[-1]
            for name in common.AOT_MODULES
            if not name.endswith(".conv")
        ),
    ]
    assert isinstance(error, AssertionError)
    assert "ValueError: bad table" in str(error)
    assert isinstance(error.__cause__, ValueError)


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


def test_an_entries_only_replay_runs_one_job_of_each_kind_alone_first():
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
    with pytest.raises(RuntimeError, match="does not nest"):
        with aot_cache.requested_entries(), aot_cache.requested_entries():
            pass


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


@pytest.fixture
def warm_up_env(tmp_path, monkeypatch):
    """A warm-up whose replay process is recorded instead of started, for
    gfx950 with 256 CUs and an empty cache directory."""
    from aiter.ops.flydsl import aot_cache, aot_warm_up

    table = tmp_path / "a8w8_bpreshuffle_tuned_gemm.csv"
    rows = ["gfx950,256,1,64,128", "gfx950,256,8,64,128", "gfx950,256,1,64,256"]
    table.write_text("\n".join(["gfx,cu_num,M,N,K", *rows]) + "\n")
    state = SimpleNamespace(table=str(table), commands=[], returncode=0, path=table)

    def run(command, env, **kwargs):
        state.commands.append((command, env))
        return SimpleNamespace(returncode=state.returncode)

    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "aot"))
    for name in ("AITER_FLYDSL_AOT_RUNTIME_BUILD", "COMPILE_ONLY", "AITER_AOT_REPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AITER_FLYDSL_AOT_CACHE", raising=False)
    monkeypatch.setenv(aot_warm_up.ENV, "1")
    monkeypatch.setattr(aot_cache, "_target_arch", lambda: "gfx950")
    monkeypatch.setattr(aot_cache, "_cu_num", lambda: 256)
    monkeypatch.setattr(aot_warm_up.subprocess, "run", run)
    monkeypatch.setattr(aot_warm_up, "_done", set())
    state.new_process = lambda: monkeypatch.setattr(aot_warm_up, "_done", set())
    return state


_GEMM = "aiter.aot.flydsl.gemm"


def test_warm_up_replays_a_table_once_and_stamps_it(warm_up_env, tmp_path):
    from aiter.ops.flydsl import aot_warm_up

    table = warm_up_env.table
    assert aot_warm_up.warm_up(_GEMM, table)
    assert aot_warm_up.warm_up(_GEMM, table)
    [(command, env)] = warm_up_env.commands
    # python -c <runner> <aiter's parent directory> <module> <its arguments>
    assert command[1] == "-c" and command[4] == _GEMM
    assert (pathlib.Path(command[3]) / "aiter" / "__init__.py").samefile(
        pathlib.Path(aot_warm_up.__file__).parents[2] / "__init__.py"
    )
    assert command[5:] == ["--arch", "gfx950", "--csv", table] + [
        "--entries-only",
        "--only",
        "cu_num=256",
    ]
    # The replay process of the arch: aiter imported for it, the GPUs hidden.
    assert env["GPU_ARCHS"] == "gfx950" and env["AITER_AOT_REPLAY"] == "1"
    assert env["HIP_VISIBLE_DEVICES"] == "" and env[aot_warm_up.ENV] == "0"
    assert env["AITER_FLYDSL_AOT_CACHE_DIR"] == str(tmp_path / "aot")

    # Another process finds the stamp, and so does a lookup that names the
    # same target; another target, or an edited table, does not.
    warm_up_env.new_process()
    aot_warm_up.warm_up(_GEMM, table)
    aot_warm_up.warm_up(_GEMM, table, gfx="gfx950", cu_num=256)
    assert len(warm_up_env.commands) == 1
    aot_warm_up.warm_up(_GEMM, table, gfx="gfx942", cu_num=80)
    assert warm_up_env.commands[-1][0][-1] == "cu_num=80"
    assert warm_up_env.commands[-1][1]["GPU_ARCHS"] == "gfx942"
    assert warm_up_env.commands[-1][0][5:7] == ["--arch", "gfx942"]
    warm_up_env.path.write_text("gfx,cu_num,M,N,K\ngfx950,256,1,64,128\n")
    warm_up_env.new_process()
    aot_warm_up.warm_up(_GEMM, table)
    assert len(warm_up_env.commands) == 3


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
def test_a_warm_up_takes_few_workers(warm_up_env, monkeypatch, cpus, env, workers):
    """Not a build's budget: it runs beside the process that waits for it."""
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: range(cpus))
    for name in ("AITER_FLYDSL_AOT_WARM_UP_JOBS", "AITER_MAX_JOBS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert aot_warm_up._workers() == workers
    aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    [(_, child_env)] = warm_up_env.commands
    assert child_env["AITER_MAX_JOBS"] == str(workers)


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
    assert aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    assert not warm_up_env.commands


def test_a_failed_warm_up_is_not_repeated(warm_up_env):
    """Else every rank waiting for the lock, and every later run, would
    replay a table one of whose rows cannot be replayed."""
    from aiter.ops.flydsl import aot_warm_up

    warm_up_env.returncode = 1
    assert aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    assert len(warm_up_env.commands) == 1
    warm_up_env.new_process()
    warm_up_env.returncode = 0
    assert aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    assert len(warm_up_env.commands) == 1
    # Removing the .failed file, which names the log, runs it again.
    [failed] = (warm_up_env.path.parent / "aot").rglob("*.failed")
    assert "exit 1" in failed.read_text() and ".log" in failed.read_text()
    failed.unlink()
    warm_up_env.new_process()
    aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    assert len(warm_up_env.commands) == 2


def test_a_process_that_waits_goes_on_once_its_shape_is_stamped(
    warm_up_env, monkeypatch
):
    """Not once every replay queued before it has run: another process holds
    the lock for another shape's replay while this one's stamp appears."""
    import fcntl
    import time

    from aiter.ops.flydsl import aot_warm_up

    aot_warm_up.warm_up(_GEMM, warm_up_env.table, n=1, k=1)  # makes the lock file
    [lock_path] = (warm_up_env.path.parent / "aot").rglob("warm_up.lock")
    stamps = lambda: set((warm_up_env.path.parent / "aot").rglob("*.done"))
    before = stamps()
    aot_warm_up.warm_up(_GEMM, warm_up_env.table, n=64, k=128)
    [stamp] = stamps() - before
    text = stamp.read_text()
    stamp.unlink()
    warm_up_env.new_process()
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stamp.write_text(text)  # the other process's replay of it ended
        assert len(waits) < 10, "the waiting process did not see the stamp"

    clock = SimpleNamespace(sleep=sleep, monotonic=time.monotonic, time=time.time)
    monkeypatch.setattr(aot_warm_up, "time", clock)  # not the global time.sleep
    with open(lock_path, "a") as held:  # another open file: another process
        fcntl.flock(held, fcntl.LOCK_EX)
        assert aot_warm_up.warm_up(_GEMM, warm_up_env.table, n=64, k=128)
    assert len(waits) == 3 and len(warm_up_env.commands) == 2  # no replay of its own


def test_a_declared_variable_warms_the_table_up_again(warm_up_env, monkeypatch):
    """Entries are filed under the variables their caches declare."""
    from aiter.aot.flydsl.sources import COMMON_ENV
    from aiter.ops.flydsl import aot_warm_up

    aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    monkeypatch.setenv(COMMON_ENV[0], "another value")
    warm_up_env.new_process()
    aot_warm_up.warm_up(_GEMM, warm_up_env.table)
    assert len(warm_up_env.commands) == 2


def test_a_compile_only_lookup_leaves_the_warm_up_for_later(warm_up_env, monkeypatch):
    from aiter.ops import gemm_op_common
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setattr(gemm_op_common, "_WARMED_SHAPES", set())
    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert not aot_warm_up.warm_up(_GEMM, warm_up_env.table, n=64, k=128)
    gemm_op_common.warm_up_tuned_shape(warm_up_env.table, 64, 128)
    assert not warm_up_env.commands and not gemm_op_common._WARMED_SHAPES
    monkeypatch.delenv("COMPILE_ONLY")
    gemm_op_common.warm_up_tuned_shape(warm_up_env.table, 64, 128)
    gemm_op_common.warm_up_tuned_shape(warm_up_env.table, 64, 128)
    assert len(warm_up_env.commands) == 1


def test_only_a_table_with_a_replay_is_warmed_up(warm_up_env, monkeypatch, tmp_path):
    from aiter.ops import gemm_op_common

    monkeypatch.setattr(gemm_op_common, "_WARMED_SHAPES", set())
    rows = "gfx,cu_num,M,N,K\ngfx950,256,1,64,128\n"
    other = tmp_path / "a8w8_tuned_gemm.csv"  # the CK table: no FlyDSL replay
    other.write_text(rows)
    gemm_op_common.warm_up_tuned_shape(str(other), 64, 128)
    # A table whose replay cannot reach its FlyDSL kernels (Table.warm_up).
    routed = tmp_path / "a8w8_blockscale_tuned_gemm.csv"
    routed.write_text(rows)
    gemm_op_common.warm_up_tuned_shape(str(routed), 64, 128)
    # And a shape the table has no row of: its first launch builds the
    # heuristic's kernel, a replay process would only select no job.
    gemm_op_common.warm_up_tuned_shape(warm_up_env.table, 64, 999)
    assert not warm_up_env.commands
    assert len(gemm_op_common._WARMED_SHAPES) == 3  # each settled, none asked again
    gemm_op_common.warm_up_tuned_shape(warm_up_env.table, 64, 128, "gfx950", 256)
    assert len(warm_up_env.commands) == 1


def test_a_shape_has_rows_as_the_replay_will_select_them(tmp_path):
    from aiter.ops import gemm_op_common

    table = tmp_path / "bf16_tuned_gemm.csv"
    table.write_text(
        "gfx,cu_num,M,N,K,bias,w_scale_block,q_dtype_w\n"
        "gfx950,256,1,64,128,1,0,torch.float8_e4m3fn\n"  # as a merge writes them
        "gfx950,256,1,64.0,256.0,False,32x32,torch.float8_e4m3fn\n"
    )
    has = lambda n, k, **cells: gemm_op_common._has_tuned_rows(str(table), n, k, cells)
    assert has(64, 128, bias="True") and not has(64, 128, bias="False")
    assert has(64, 128, w_scale_block="128x128")  # 0: the column's default
    assert has(64, 256, bias="False", w_scale_block="32x32")
    assert not has(64, 256, w_scale_block="1x32") and not has(64, 512)
    # What gemm_a8w8_ASM asks of every shape: no int8 row, no replay process.
    assert not has(64, 128, q_dtype_w="torch.int8")
    assert has(64, 128, q_dtype_w="torch.float8_e4m3fn")


def test_a_bad_timeout_is_the_default(monkeypatch):
    from aiter.ops.flydsl import aot_warm_up

    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_TIMEOUT", "30m")
    assert aot_warm_up._timeout() == 1800
    monkeypatch.setenv("AITER_FLYDSL_AOT_WARM_UP_TIMEOUT", "30")
    assert aot_warm_up._timeout() == 30


def test_a_fork_during_a_warm_up_does_not_inherit_its_lock():
    from aiter.ops.flydsl import aot_warm_up

    with aot_warm_up._lock:  # another thread's replay, at the fork
        pid = os.fork()
        if pid == 0:  # the child: its own lock must be free
            os._exit(0 if aot_warm_up._lock.acquire(timeout=5) else 1)
        _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0


def test_a_lookup_warms_up_its_own_shape_only(warm_up_env, monkeypatch):
    """Not the table: by default the runtime reads the merged table of every
    model, most of whose shapes a process never meets."""
    import torch

    from aiter.ops import gemm_op_common

    monkeypatch.setattr(gemm_op_common, "_WARMED_SHAPES", set())
    table = warm_up_env.table
    shape = dict(bias=False, dtype="torch.bfloat16", outdtype=torch.bfloat16)
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)  # every M asks
    [(command, _)] = warm_up_env.commands
    assert command[command.index("--only") + 1 :] == [
        "cu_num=256",
        "bias=False",
        "dtype=torch.bfloat16",
        "k=128",
        "n=64",
        "outdtype=torch.bfloat16",
    ]
    # Another shape of the table, or another value of a key column, is its own.
    gemm_op_common.warm_up_tuned_shape(table, 64, 256, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **{**shape, "bias": True})
    assert len(warm_up_env.commands) == 3
    # And a later process finds each one's stamp.
    monkeypatch.setattr(gemm_op_common, "_WARMED_SHAPES", set())
    warm_up_env.new_process()
    gemm_op_common.warm_up_tuned_shape(table, 64, 128, **shape)
    gemm_op_common.warm_up_tuned_shape(table, 64, 256, **shape)
    assert len(warm_up_env.commands) == 3
