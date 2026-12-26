# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU policy tests and gfx942 GPU checks for the FP8-KV split partials op.

The CPU tests import the real module. They do not install import stubs, so
``sys.modules`` only gains the modules that import actually loads. A checkout
with no ROCm tree gets a throwaway version file for that import, then the
previous environment is restored and the directory is removed.
"""

import math
import os
import shutil
import sys
import tempfile
import time

import pytest
import torch

_CPU_IMPORT_ROOT = None
_CPU_IMPORT_SAVED: dict[str, str | None] = {}


def _rocm_version_present(home: str) -> bool:
    return os.path.isfile(os.path.join(home, ".info", "version")) or os.path.isfile(
        os.path.join(home, "include", "hip", "hip_version.h")
    )


def _prepare_cpu_import() -> None:
    """Import on Linux needs a HIP version file before any GPU is used."""
    global _CPU_IMPORT_ROOT
    if shutil.which("hipconfig"):
        return
    home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or "/opt/rocm"
    if _rocm_version_present(home):
        return
    root = tempfile.mkdtemp(prefix="aiter-cpu-rocm-")
    os.makedirs(os.path.join(root, ".info"))
    with open(os.path.join(root, ".info", "version"), "w", encoding="utf-8") as handle:
        handle.write("6.3.0\n")
    # Package init otherwise builds module_aiter_core. These tests import the
    # op modules themselves and do not launch that build.
    updates = {"ROCM_HOME": root, "AITER_TRITON_ONLY": "1", "GPU_ARCHS": "gfx942"}
    for key, value in updates.items():
        _CPU_IMPORT_SAVED[key] = os.environ.get(key)
        if key == "ROCM_HOME":
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    _CPU_IMPORT_ROOT = root


def _restore_cpu_import() -> None:
    for key, old in _CPU_IMPORT_SAVED.items():
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old
    if _CPU_IMPORT_ROOT is not None:
        shutil.rmtree(_CPU_IMPORT_ROOT, ignore_errors=True)


_prepare_cpu_import()
try:
    import aiter.ops.mla_sparse_prefill as prefill
    import aiter.ops.mla_sparse_v41_fp8kv_gfx942 as op
    from aiter.jit import core as jit_core
finally:
    _restore_cpu_import()

DIM = 512
_SPLITS = (20, 10, 5, 3, 2)
_LOADED_AT_IMPORT = "module_mla_sparse_v41_fp8kv_gfx942" in jit_core.__mds
_PUBLIC = (
    "mla_sparse_v41_fp8kv_gfx942_applies",
    "mla_sparse_v41_fp8kv_gfx942_num_splits",
    "mla_sparse_v41_fp8kv_gfx942_supported",
    "mla_sparse_v41_fp8kv_split_partials_gfx942",
    "warm_up_mla_sparse_v41_fp8kv_gfx942",
)


def _expected_splits(tokens, avg_keys, cu_count=80):
    if tokens == 0:
        return 1
    pairs = 2 * cu_count
    cap = max(1, int(avg_keys // 32))
    return next((s for s in _SPLITS if tokens * s <= pairs and s <= cap), 1)


def test_num_splits_matches_the_80_cu_policy():
    assert op.mla_sparse_v41_fp8kv_gfx942_num_splits(80, 640) == 2
    assert op.mla_sparse_v41_fp8kv_gfx942_num_splits(81, 640) == 1
    anchors = (
        (6, 640, 20),
        (8, 640, 20),
        (16, 640, 10),
        (32, 640, 5),
        (64, 640, 2),
        (80, 640, 2),
        (81, 640, 1),
        (1024, 640, 1),
        (8, 100, 3),
        (8, 40, 1),
    )
    for tokens, avg_keys, splits in anchors:
        assert op.mla_sparse_v41_fp8kv_gfx942_num_splits(tokens, avg_keys) == splits
    # A smaller grid changes the pair budget: 8 * 10 == 80.
    assert op.mla_sparse_v41_fp8kv_gfx942_num_splits(8, 640, cu_count=40) == 10
    for tokens in range(161):
        for avg_keys in range(2049):
            got = op.mla_sparse_v41_fp8kv_gfx942_num_splits(tokens, avg_keys)
            assert got == _expected_splits(tokens, avg_keys)
            assert got <= max(1, avg_keys // 32) or got == 1
    assert op.mla_sparse_v41_fp8kv_gfx942_num_splits(0, float("nan")) == 1


@pytest.mark.parametrize(
    "avg_keys", [float("nan"), float("inf"), float("-inf"), -1, True]
)
def test_num_splits_rejects_a_bad_average(avg_keys):
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_gfx942_num_splits(8, avg_keys)


@pytest.mark.parametrize("cu_count", [0, -1])
def test_num_splits_rejects_a_bad_cu_count(cu_count):
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_gfx942_num_splits(8, 64, cu_count=cu_count)


def test_num_splits_rejects_negative_tokens():
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_gfx942_num_splits(-1, 64)


def test_supported_shape_and_arch():
    ok = {"arch": "gfx942", "cu_count": 80}
    assert op.mla_sparse_v41_fp8kv_gfx942_supported(6, 16, **ok)
    assert op.mla_sparse_v41_fp8kv_gfx942_supported(80, 1, **ok)
    assert op.mla_sparse_v41_fp8kv_gfx942_supported(80, 8, **ok)
    assert op.mla_sparse_v41_fp8kv_gfx942_supported(80, 16, **ok)
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(5, 16, **ok)
    assert op.mla_sparse_v41_fp8kv_gfx942_supported(5, 16, min_tokens=5, **ok)
    for heads in (0, 17, 32):
        assert not op.mla_sparse_v41_fp8kv_gfx942_supported(8, heads, **ok)
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(8, 16, 576, **ok)
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(
        8, 16, arch="gfx950", cu_count=80
    )
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(
        8, 16, arch="gfx90a", cu_count=80
    )
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(
        8, 16, arch="gfx942", cu_count=304
    )


def test_supported_without_an_arch_needs_a_live_hip_device(monkeypatch):
    monkeypatch.setattr(op, "_cuda_is_available", lambda: False)
    assert not op.mla_sparse_v41_fp8kv_gfx942_supported(8, 16)


def _planes(
    rows=8,
    data_width=DIM,
    scale_width=16,
    data_offset=0,
    scale_offset=0,
    data_stride=None,
    scale_stride=None,
):
    data_stride = data_width if data_stride is None else data_stride
    scale_stride = scale_width if scale_stride is None else scale_stride
    data = torch.zeros(rows * data_stride + 16, dtype=torch.uint8)
    scale = torch.zeros(rows * scale_stride + 16, dtype=torch.uint8)
    data = data[data_offset:][: rows * data_stride].view(rows, data_stride)[
        :, :data_width
    ]
    scale = scale[scale_offset:][: rows * scale_stride].view(rows, scale_stride)[
        :, :scale_width
    ]
    return data, scale


def _baseline(tokens=8, heads=16, dim=DIM, dtype=torch.bfloat16):
    query = torch.zeros(tokens, heads, dim, dtype=dtype)
    prefix = _planes()
    extend = _planes()
    prefix_idx = torch.zeros(tokens * 600, dtype=torch.int32)
    extend_idx = torch.zeros(tokens * 40, dtype=torch.int32)
    prefix_ptr = torch.zeros(tokens + 1, dtype=torch.int32)
    extend_ptr = torch.zeros(tokens + 1, dtype=torch.int32)
    return (
        query,
        *prefix,
        prefix_idx,
        prefix_ptr,
        *extend,
        extend_idx,
        extend_ptr,
    )


@pytest.fixture(autouse=True)
def _let_cpu_tensors_reach_the_other_gates(monkeypatch, request):
    """Layout tests build CPU tensors. The real gate rejects those."""
    if getattr(request.node.obj, "_real_cuda_gate", False):
        return
    monkeypatch.setattr(op, "_query_is_cuda", lambda query: True)


def _applies(*args, **kwargs):
    kwargs.setdefault("arch", "gfx942")
    kwargs.setdefault("cu_count", 80)
    return op.mla_sparse_v41_fp8kv_gfx942_applies(*args, **kwargs)


def test_applies_accepts_a_well_formed_call():
    assert _applies(*_baseline())


def test_a_cpu_query_is_rejected_before_the_other_gates():
    args = _baseline()
    assert not op.mla_sparse_v41_fp8kv_gfx942_applies(*args, arch="gfx942", cu_count=80)
    with pytest.raises(ValueError, match="CUDA"):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(*args, 0.1, 2)


test_a_cpu_query_is_rejected_before_the_other_gates._real_cuda_gate = True


def test_e4m3fn_data_is_rejected():
    fn = getattr(torch, "float8_e4m3fn", None)
    if fn is None:
        pytest.skip("float8_e4m3fn is not available")
    args = list(_baseline())
    args[1] = torch.zeros(8, DIM, dtype=fn)
    assert not _applies(*args)
    with pytest.raises(ValueError, match="float8_e4m3fnuz"):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(*args, 0.1, 2)


def _replace(args, index, value):
    out = list(args)
    out[index] = value
    return tuple(out)


@pytest.mark.parametrize(
    "args",
    [
        _baseline(tokens=5),
        _baseline(tokens=81),
        _baseline(dtype=torch.float32),
        _baseline(dim=576),
        _baseline(heads=0),
        _baseline(heads=17),
    ],
    ids=["tokens_5", "tokens_81", "float32", "dim_576", "heads_0", "heads_17"],
)
def test_applies_refuses_one_shape_gate(args):
    assert not _applies(*args)


def test_applies_refuses_an_explicit_single_split():
    assert not _applies(*_baseline(), num_splits=1)


def _strided_query(which):
    if which == "last":
        return torch.zeros(8, 16, DIM * 2, dtype=torch.bfloat16)[..., ::2]
    if which == "token":
        width = 16 * DIM + 1
        return torch.zeros(8, width, dtype=torch.bfloat16)[:, : 16 * DIM].unflatten(
            1, (16, DIM)
        )
    width = DIM + 1
    return torch.zeros(8, 16, width, dtype=torch.bfloat16)[..., :DIM]


def _misaligned_query():
    raw = torch.zeros(8 * 16 * DIM + 8, dtype=torch.bfloat16)
    return raw[4 : 4 + 8 * 16 * DIM].view(8, 16, DIM)


@pytest.mark.parametrize(
    "query",
    [
        _strided_query("last"),
        _strided_query("token"),
        _strided_query("head"),
        _misaligned_query(),
    ],
    ids=["stride_last", "stride_token", "stride_head", "query_offset_8"],
)
def test_applies_refuses_a_query_the_kernel_cannot_load(query):
    assert not _applies(*_replace(_baseline(), 0, query))


@pytest.mark.parametrize("source", ["prefix", "extend"])
@pytest.mark.parametrize(
    "plane",
    [
        {"data_width": 256},
        {"scale_width": 8},
        {"data_stride": DIM * 2},
        {"scale_stride": 32},
        {"data_offset": 8},
        {"scale_offset": 8},
    ],
    ids=[
        "data_width",
        "scale_width",
        "data_stride",
        "scale_stride",
        "data_offset_8",
        "scale_offset_8",
    ],
)
def test_applies_refuses_one_plane_gate(source, plane):
    args = list(_baseline())
    data, scale = _planes(**plane)
    slot = 1 if source == "prefix" else 6
    args[slot], args[slot + 1] = data, scale
    assert not _applies(*args)


@pytest.mark.parametrize("source", ["prefix", "extend"])
def test_applies_refuses_a_plane_row_mismatch(source):
    args = list(_baseline())
    slot = 1 if source == "prefix" else 6
    args[slot + 1] = torch.zeros(4, 16, dtype=torch.uint8)
    assert not _applies(*args)


@pytest.mark.parametrize("index", [3, 4, 7, 8])
def test_applies_refuses_a_noncontiguous_csr_list(index):
    args = list(_baseline())
    wide = torch.zeros(args[index].numel() * 2 + 2, dtype=torch.int32)
    args[index] = wide[::2][: args[index].numel()]
    assert not args[index].is_contiguous()
    assert not _applies(*args)


@pytest.mark.parametrize("index", [3, 4, 7, 8])
def test_applies_refuses_an_int64_csr_list(index):
    args = list(_baseline())
    args[index] = args[index].to(torch.int64)
    assert not _applies(*args)


@pytest.mark.parametrize("index", [4, 8])
def test_applies_refuses_a_short_indptr(index):
    args = list(_baseline())
    args[index] = args[index][:-1]
    assert not _applies(*args)


def test_applies_refuses_arch_and_cu_count():
    assert not _applies(*_baseline(), arch="gfx950")
    assert not _applies(*_baseline(), cu_count=304)


def test_applies_refuses_capture_until_the_launcher_is_loaded(monkeypatch):
    monkeypatch.setattr(op, "_query_on_capturing_stream", lambda query: True)
    monkeypatch.setattr(op, "_jit_launcher_loaded", lambda: False)
    assert not _applies(*_baseline())
    monkeypatch.setattr(op, "_jit_launcher_loaded", lambda: True)
    assert _applies(*_baseline())


def _mock_launch(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(op, "_mla_sparse_v41_fp8kv_split_partials_gfx942_jit", fake)
    return calls


def test_split_partials_allocates_flat_fp32_outputs(monkeypatch):
    calls = _mock_launch(monkeypatch)
    query, rest = _baseline(4, 8)[0], _baseline(4, 8)[1:]
    acc, ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(query, *rest, 0.1, 2)
    assert acc.shape == (4 * 2 * 8, DIM) and acc.dtype == torch.float32
    assert ml.shape == (4 * 2 * 8, 2) and ml.dtype == torch.float32
    assert len(calls) == 1
    assert calls[0][0][-2] == pytest.approx(0.1)
    assert calls[0][0][-1] == 2


def test_split_partials_accepts_preallocated_2d_and_4d_outputs(monkeypatch):
    calls = _mock_launch(monkeypatch)
    query = _baseline(4, 8)[0]
    rest = _baseline(4, 8)[1:]
    acc2 = torch.empty(4 * 2 * 8, DIM)
    ml2 = torch.empty(4 * 2 * 8, 2)
    got_acc, got_ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query, *rest, 0.1, 2, acc2, ml2
    )
    assert got_acc.data_ptr() == acc2.data_ptr() and got_ml.data_ptr() == ml2.data_ptr()
    acc4 = torch.empty(4, 2, 8, DIM)
    ml4 = torch.empty(4, 2, 8, 2)
    got_acc, got_ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query, *rest, 0.1, 2, acc4, ml4
    )
    assert got_acc.data_ptr() == acc4.data_ptr() and got_ml.data_ptr() == ml4.data_ptr()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"softmax_scale": math.nan},
        {"softmax_scale": math.inf},
        {"num_splits": 0},
        {"num_splits": -3},
    ],
)
def test_split_partials_rejects_a_bad_scalar(monkeypatch, bad):
    calls = _mock_launch(monkeypatch)
    query = _baseline()[0]
    rest = _baseline()[1:]
    scale = bad.get("softmax_scale", 0.1)
    splits = bad.get("num_splits", 2)
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(query, *rest, scale, splits)
    assert calls == []


def test_split_partials_rejects_bad_layouts(monkeypatch):
    calls = _mock_launch(monkeypatch)
    good = _baseline()
    cases = [
        _replace(good, 0, _baseline(dtype=torch.float32)[0]),
        _replace(good, 0, _misaligned_query()),
        _replace(good, 0, _strided_query("head")),
        _replace(good, 1, _planes(data_width=256)[0]),
        _replace(good, 3, good[3].to(torch.int64)),
        _replace(good, 4, good[4][:-1]),
    ]
    for args in cases:
        with pytest.raises(ValueError):
            op.mla_sparse_v41_fp8kv_split_partials_gfx942(*args, 0.1, 2)
    query = good[0]
    rest = good[1:]
    wrong = torch.empty(query.shape[0] * 2 * query.shape[1], DIM, dtype=torch.float16)
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(query, *rest, 0.1, 2, wrong)
    ragged = torch.empty(query.shape[0] * 2 * query.shape[1], DIM + 1)[:, :DIM]
    with pytest.raises(ValueError):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(query, *rest, 0.1, 2, ragged)
    assert calls == []


def test_split_partials_rejects_non_tensor_inputs(monkeypatch):
    calls = _mock_launch(monkeypatch)
    good = _baseline()
    with pytest.raises(TypeError, match="query"):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(None, *good[1:], 0.1, 2)
    with pytest.raises(TypeError, match="prefix_data"):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(
            good[0], object(), *good[2:], 0.1, 2
        )
    with pytest.raises(TypeError, match="part_acc"):
        op.mla_sparse_v41_fp8kv_split_partials_gfx942(*good, 0.1, 2, "not-a-tensor")
    assert calls == []


def test_split_partials_empty_tokens_do_not_launch(monkeypatch):
    calls = _mock_launch(monkeypatch)
    query = torch.zeros(0, 8, DIM, dtype=torch.bfloat16)
    prefix = _planes(rows=0)
    extend = _planes(rows=0)
    empty = torch.zeros(0, dtype=torch.int32)
    ptr = torch.zeros(1, dtype=torch.int32)
    acc, ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query, *prefix, empty, ptr, *extend, empty, ptr, 0.1, 2
    )
    assert acc.shape == (0, DIM) and ml.shape == (0, 2)
    assert calls == []


def _compile_ops_binding(fn):
    seen = set()
    stack = [fn]
    while stack:
        cur = stack.pop()
        if not callable(cur) or id(cur) in seen:
            continue
        seen.add(id(cur))
        names = getattr(getattr(cur, "__code__", None), "co_freevars", ())
        bound = {}
        for name, cell in zip(names, cur.__closure__ or ()):
            try:
                bound[name] = cell.cell_contents
            except ValueError:
                continue
            if callable(bound[name]):
                stack.append(bound[name])
        if {"_md_name", "loadName", "develop"} <= set(bound):
            return bound
        wrapped = getattr(cur, "__wrapped__", None)
        if callable(wrapped):
            stack.append(wrapped)
    raise AssertionError("compile_ops binding not found")


def test_import_does_not_compile_and_names_the_launcher():
    assert not _LOADED_AT_IMPORT
    bound = _compile_ops_binding(op._mla_sparse_v41_fp8kv_split_partials_gfx942_jit)
    assert bound["_md_name"] == "module_mla_sparse_v41_fp8kv_gfx942"
    assert bound["loadName"] == "mla_sparse_v41_fp8kv_split_partials_gfx942"
    assert bound["develop"] is True
    assert hasattr(torch.ops.aiter, "_mla_sparse_v41_fp8kv_split_partials_gfx942_jit")


def test_prefill_exports_the_five_symbols():
    for name in _PUBLIC:
        assert name in op.__all__
        assert name in prefill.__all__
        assert getattr(prefill, name) is getattr(op, name)


def test_cpu_import_shim_leaves_no_stub_and_restores_the_process():
    assert sys.modules["aiter.ops.mla_sparse_v41_fp8kv_gfx942"] is op
    assert not getattr(sys.modules["aiter"], "__aiter_stub__", False)
    if _CPU_IMPORT_ROOT is None:
        return
    assert not os.path.exists(_CPU_IMPORT_ROOT)
    for key, old in _CPU_IMPORT_SAVED.items():
        assert os.environ.get(key) == old


def test_warm_up_without_a_gpu_raises(monkeypatch):
    monkeypatch.setattr(op, "_cuda_is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        op.warm_up_mla_sparse_v41_fp8kv_gfx942()


def test_warm_up_calls_a_mocked_launcher_with_empty_tokens(monkeypatch):
    seen = []

    def fake(*args):
        seen.append(args)

    monkeypatch.setattr(op, "_mla_sparse_v41_fp8kv_split_partials_gfx942_jit", fake)
    monkeypatch.setattr(op, "_cuda_is_available", lambda: False)
    op.warm_up_mla_sparse_v41_fp8kv_gfx942()
    query, data, scale, indices, indptr, *_rest = seen[0]
    assert query.shape == (0, 1, DIM) and query.dtype == torch.bfloat16
    assert data.shape == (0, DIM) and scale.shape == (0, 16)
    assert indices.numel() == 0 and indptr.shape == (1,)
    assert seen[0][-2] == 1.0 and seen[0][-1] == 1
    assert query.device.type == "cpu"


def _gfx942_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx942"


gfx942_only = pytest.mark.skipif(not _gfx942_ready(), reason="gfx942 GPU required")

_PREFIX_COUNTS = (0, 1, 15, 16, 17, 37, 512, 300)
_EXTEND_COUNTS = (128, 5, 0, 1, 128, 77, 33)
_LOG2E = 1.4426950408889634
_NEG = -3.4028234663852886e38
_FP8_MAX = 240.0


def _ceil_pow2_code(value):
    bits = value.float().contiguous().view(torch.int32)
    return (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def _quantize_mxfp8(rows):
    grouped = rows.float().reshape(-1, 32)
    amax = grouped.abs().amax(-1).clamp(min=1e-10)
    code = _ceil_pow2_code(amax * (1.0 / _FP8_MAX))
    recip = ((254 - code.to(torch.int32)).clamp(min=0) << 23).view(torch.float32)
    values = (grouped * recip[:, None]).clamp(-_FP8_MAX, _FP8_MAX)
    data = values.to(torch.float8_e4m3fnuz).reshape(rows.shape[0], DIM).contiguous()
    scale = (
        code.to(torch.uint8)
        .view(torch.float8_e8m0fnu)
        .reshape(rows.shape[0], 16)
        .contiguous()
    )
    return data, scale


def _dequantize(data, scale):
    values = data.view(torch.float8_e4m3fnuz).float().unflatten(-1, (-1, 32))
    steps = torch.exp2(scale.view(torch.uint8).float() - 127)
    return (values * steps[..., None]).flatten(-2)


def _csr(counts, rows, generator, device="cuda"):
    chunks = [
        torch.randperm(rows, device=device, generator=generator)[:n]
        for n in counts
        if n
    ]
    idx = (
        torch.cat(chunks).int()
        if chunks
        else torch.empty(0, device=device, dtype=torch.int32)
    )
    if idx.numel() > 3:
        idx = idx.clone()
        idx[:: max(1, idx.numel() // 7)] = -1
    ptr = torch.tensor([0, *counts], device=device, dtype=torch.int32).cumsum(0).int()
    return idx.contiguous(), ptr.contiguous()


def _case(tokens, heads, splits, seed, device="cuda"):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    prefix_counts = [_PREFIX_COUNTS[t % len(_PREFIX_COUNTS)] for t in range(tokens)]
    extend_counts = [_EXTEND_COUNTS[t % len(_EXTEND_COUNTS)] for t in range(tokens)]
    pool_rows, extend_rows = 4096, 4096
    query = torch.randn(
        tokens, heads, DIM, device=device, generator=generator
    ).bfloat16()
    prefix = _quantize_mxfp8(
        torch.randn(pool_rows, DIM, device=device, generator=generator)
    )
    extend = _quantize_mxfp8(
        torch.randn(extend_rows, DIM, device=device, generator=generator)
    )
    prefix_idx, prefix_ptr = _csr(prefix_counts, pool_rows, generator, device)
    extend_idx, extend_ptr = _csr(extend_counts, extend_rows, generator, device)
    sink = torch.randn(heads, device=device, generator=generator)
    return (
        query,
        prefix,
        prefix_idx,
        prefix_ptr,
        extend,
        extend_idx,
        extend_ptr,
        sink,
        splits,
    )


def _reference(
    query, prefix, prefix_idx, prefix_ptr, extend, extend_idx, extend_ptr, sink, scale
):
    pool = _dequantize(*prefix)
    ext = _dequantize(*extend)
    kv = torch.cat([pool, ext], 0)
    tokens, heads, _ = query.shape
    out = torch.zeros(tokens, heads, DIM, device=query.device, dtype=torch.float32)
    q = query.float()
    n_pool = pool.shape[0]
    for t in range(tokens):
        parts = []
        ps, pe = int(prefix_ptr[t]), int(prefix_ptr[t + 1])
        es, ee = int(extend_ptr[t]), int(extend_ptr[t + 1])
        if pe > ps:
            parts.append(prefix_idx[ps:pe].long())
        if ee > es:
            got = extend_idx[es:ee].long()
            parts.append(torch.where(got >= 0, got + n_pool, got))
        if not parts:
            continue
        idx = torch.cat(parts)
        valid = idx >= 0
        gathered = kv.index_select(0, idx.clamp(min=0))
        gathered = torch.where(
            valid[:, None], gathered, torch.zeros((), device=kv.device)
        )
        scores = q[t] @ gathered.T * scale
        scores = scores.masked_fill(~valid.view(1, -1), float("-inf"))
        combined = torch.cat([scores, sink.float().view(heads, 1)], -1)
        cmax = combined.amax(-1, keepdim=True)
        cmax = torch.where(torch.isneginf(cmax), torch.zeros_like(cmax), cmax)
        weights = (combined - cmax).exp()
        weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-30)
        out[t] = weights[:, :-1] @ gathered
    return out


def _combine(part_acc, part_ml, sink, tokens, splits, heads):
    acc = part_acc.view(tokens, splits, heads, DIM)
    ml = part_ml.view(tokens, splits, heads, 2)
    m, lse = ml[..., 0], ml[..., 1]
    sink_m = sink.float() * _LOG2E
    m_final = torch.maximum(m.amax(1), sink_m.view(1, heads))
    weight = torch.exp2(m - m_final[:, None, :])
    l_final = torch.exp2(sink_m.view(1, heads) - m_final) + (lse * weight).sum(1)
    summed = (acc * weight[..., None]).sum(1)
    return torch.where(
        (l_final > 0)[..., None],
        summed / l_final.clamp(min=1e-30)[..., None],
        torch.zeros_like(summed),
    )


def _launch(case, **kwargs):
    query, prefix, prefix_idx, prefix_ptr, extend, extend_idx, extend_ptr, _, splits = (
        case
    )
    return op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query,
        prefix[0],
        prefix[1],
        prefix_idx,
        prefix_ptr,
        extend[0],
        extend[1],
        extend_idx,
        extend_ptr,
        DIM**-0.5,
        splits,
        **kwargs,
    )


@gfx942_only
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize(
    "tokens, splits",
    [(5, 20), (6, 20), (8, 20), (16, 10), (32, 5), (64, 2), (80, 2)],
)
def test_split_partials_match_the_fp32_reference(heads, tokens, splits):
    torch.manual_seed(7)
    case = _case(tokens, heads, splits, seed=7 + tokens + heads)
    acc, ml = _launch(case)
    got = _combine(acc, ml, case[7], tokens, splits, heads)
    expected = _reference(*case[:8], DIM**-0.5)
    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)


@gfx942_only
@pytest.mark.parametrize("heads", [1, 5, 7])
@pytest.mark.parametrize("tokens, splits", [(8, 20), (16, 10)])
def test_split_partials_match_the_fp32_reference_for_partial_head_counts(
    heads, tokens, splits
):
    torch.manual_seed(17)
    case = _case(tokens, heads, splits, seed=17 + tokens + heads)
    acc, ml = _launch(case)
    got = _combine(acc, ml, case[7], tokens, splits, heads)
    expected = _reference(*case[:8], DIM**-0.5)
    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)


@gfx942_only
def test_uint8_and_fp8_plane_views_match_bitwise():
    case = _case(8, 16, 20, seed=3)
    acc_f, ml_f = _launch(case)
    query, prefix, prefix_idx, prefix_ptr, extend, extend_idx, extend_ptr, _, splits = (
        case
    )
    acc_b, ml_b = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query,
        prefix[0].view(torch.uint8),
        prefix[1].view(torch.uint8),
        prefix_idx,
        prefix_ptr,
        extend[0].view(torch.uint8),
        extend[1].view(torch.uint8),
        extend_idx,
        extend_ptr,
        DIM**-0.5,
        splits,
    )
    assert torch.equal(acc_f, acc_b) and torch.equal(ml_f, ml_b)


@gfx942_only
def test_strided_query_matches_its_contiguous_copy():
    case = _case(8, 16, 20, seed=5)
    query = case[0]
    padded = torch.zeros(
        query.shape[0], query.shape[1] * 2, DIM, device="cuda", dtype=torch.bfloat16
    )
    padded[:, ::2, :] = query
    strided = padded[:, ::2, :]
    assert strided.stride(1) % 8 == 0 and strided.data_ptr() % 16 == 0
    acc_s, ml_s = _launch((strided, *case[1:]))
    acc_c, ml_c = _launch((strided.contiguous(), *case[1:]))
    assert torch.equal(acc_s, acc_c) and torch.equal(ml_s, ml_c)


@gfx942_only
@pytest.mark.parametrize("kind", ["empty", "holes"])
def test_a_token_with_no_valid_keys_writes_the_empty_sentinel(kind):
    tokens, heads, splits = 2, 4, 3
    query = torch.randn(tokens, heads, DIM, device="cuda").bfloat16()
    prefix = _quantize_mxfp8(torch.randn(32, DIM, device="cuda"))
    extend = _quantize_mxfp8(torch.randn(32, DIM, device="cuda"))
    if kind == "empty":
        prefix_idx = extend_idx = torch.empty(0, device="cuda", dtype=torch.int32)
        prefix_ptr = extend_ptr = torch.zeros(
            tokens + 1, device="cuda", dtype=torch.int32
        )
    else:
        prefix_idx = torch.full((tokens * 4,), -1, device="cuda", dtype=torch.int32)
        extend_idx = torch.full((tokens * 2,), -1, device="cuda", dtype=torch.int32)
        prefix_ptr = torch.arange(
            0, (tokens + 1) * 4, 4, device="cuda", dtype=torch.int32
        )
        extend_ptr = torch.arange(
            0, (tokens + 1) * 2, 2, device="cuda", dtype=torch.int32
        )
    acc, ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query,
        prefix[0],
        prefix[1],
        prefix_idx,
        prefix_ptr,
        extend[0],
        extend[1],
        extend_idx,
        extend_ptr,
        DIM**-0.5,
        splits,
    )
    assert torch.equal(acc, torch.zeros_like(acc))
    assert torch.equal(ml[..., 1], torch.zeros_like(ml[..., 1]))
    sentinel = torch.empty_like(ml[..., 0]).fill_(_NEG)
    assert torch.equal(ml[..., 0], sentinel)


@gfx942_only
def test_preallocated_4d_outputs_match_flat_outputs_bitwise():
    case = _case(6, 8, 20, seed=9)
    tokens, heads, splits = 6, 8, 20
    acc4 = torch.empty(tokens, splits, heads, DIM, device="cuda")
    ml4 = torch.empty(tokens, splits, heads, 2, device="cuda")
    _launch(case, part_acc=acc4, part_ml=ml4)
    acc2, ml2 = _launch(case)
    assert torch.equal(acc4.view_as(acc2), acc2) and torch.equal(ml4.view_as(ml2), ml2)


@gfx942_only
def test_empty_batch_returns_empty_outputs():
    query = torch.empty(0, 8, DIM, device="cuda", dtype=torch.bfloat16)
    prefix = _quantize_mxfp8(torch.randn(4, DIM, device="cuda"))
    extend = _quantize_mxfp8(torch.randn(4, DIM, device="cuda"))
    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    ptr = torch.zeros(1, device="cuda", dtype=torch.int32)
    acc, ml = op.mla_sparse_v41_fp8kv_split_partials_gfx942(
        query,
        prefix[0],
        prefix[1],
        empty,
        ptr,
        extend[0],
        extend[1],
        empty,
        ptr,
        0.1,
        2,
    )
    assert acc.shape == (0, DIM) and ml.shape == (0, 2)


@gfx942_only
def test_cuda_graph_replay_matches_eager():
    case = _case(8, 16, 20, seed=13)
    op.warm_up_mla_sparse_v41_fp8kv_gfx942()
    eager_acc, eager_ml = _launch(case)
    graph_acc = torch.empty_like(eager_acc)
    graph_ml = torch.empty_like(eager_ml)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _launch(case, part_acc=graph_acc, part_ml=graph_ml)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_acc, eager_acc) and torch.equal(graph_ml, eager_ml)


@gfx942_only
def test_two_devices_match_the_reference_with_the_current_device_left_at_zero():
    """Local multi-GPU HipDeviceGuard check (non-distributed op; not for 8-GPU CI)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("need two gfx942 devices")
    torch.cuda.set_device(0)
    scale = DIM**-0.5
    for dev in (0, 1):
        assert torch.cuda.current_device() == 0
        case = _case(8, 16, 20, seed=20 + dev, device=f"cuda:{dev}")
        assert case[0].device == torch.device("cuda", dev)
        acc, ml = _launch(case)
        assert acc.device == torch.device("cuda", dev)
        assert torch.cuda.current_device() == 0
        got = _combine(acc, ml, case[7], 8, 20, 16)
        expected = _reference(*case[:8], scale)
        torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
    assert torch.cuda.current_device() == 0


@gfx942_only
def test_supported_follows_the_live_cu_count():
    from aiter.jit.utils.chip_info import get_cu_num

    assert op.mla_sparse_v41_fp8kv_gfx942_supported(16, 16) is (get_cu_num() == 80)


def _case_tensors(case):
    query, prefix, prefix_idx, prefix_ptr, extend, extend_idx, extend_ptr, _, _ = case
    return (
        query,
        prefix[0],
        prefix[1],
        prefix_idx,
        prefix_ptr,
        extend[0],
        extend[1],
        extend_idx,
        extend_ptr,
    )


@gfx942_only
def test_applies_matches_live_supported_without_overrides():
    from aiter.jit.utils.chip_info import get_cu_num_device

    tensors = _case_tensors(_case(8, 16, 20, seed=23))
    query = tensors[0]
    assert op._live_arch(query.device) == "gfx942"
    assert op._live_cus(query.device) == get_cu_num_device(query.device.index)
    expected = op.mla_sparse_v41_fp8kv_gfx942_supported(8, 16, device=query.device)
    assert op.mla_sparse_v41_fp8kv_gfx942_applies(*tensors) is expected


test_applies_matches_live_supported_without_overrides._real_cuda_gate = True


@gfx942_only
def test_applies_during_capture_tracks_real_jit_module_cache(monkeypatch):
    tensors = _case_tensors(_case(8, 16, 20, seed=29))
    dummy = torch.zeros(1, device="cuda")
    stream = torch.cuda.Stream()
    monkeypatch.delitem(jit_core.__mds, op._MD, raising=False)
    assert not op._jit_launcher_loaded()
    torch.cuda.synchronize()
    graph_before = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_before, stream=stream):
        dummy.add_(1)
        before = op.mla_sparse_v41_fp8kv_gfx942_applies(*tensors, cu_count=80)
    assert before is False

    monkeypatch.undo()
    op.warm_up_mla_sparse_v41_fp8kv_gfx942()
    assert op._MD in jit_core.__mds
    assert op._jit_launcher_loaded() is True
    torch.cuda.synchronize()
    graph_after = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_after, stream=stream):
        dummy.add_(1)
        after = op.mla_sparse_v41_fp8kv_gfx942_applies(*tensors, cu_count=80)
    assert after is True


test_applies_during_capture_tracks_real_jit_module_cache._real_cuda_gate = True


@gfx942_only
def test_cpp_validation_rejects_invalid_inputs_directly():
    op.warm_up_mla_sparse_v41_fp8kv_gfx942()
    tokens, heads, splits = 4, 8, 2
    tensors = _case_tensors(_case(tokens, heads, splits, seed=31))
    rows = tokens * splits * heads
    acc = torch.empty(rows, DIM, device="cuda")
    ml = torch.empty(rows, 2, device="cuda")
    scale = DIM**-0.5
    base = (*tensors, acc, ml, scale, splits)

    bad_cases = [
        _replace(base, 0, tensors[0].float()),
        _replace(base, 9, torch.empty(rows, DIM + 1, device="cuda")[:, :DIM]),
        _replace(base, 10, torch.empty(rows, 3, device="cuda")),
        _replace(base, 4, tensors[4][:-1]),
        _replace(base, 11, float("nan")),
        _replace(base, 12, 0),
    ]
    for args in bad_cases:
        with pytest.raises(RuntimeError):
            op._mla_sparse_v41_fp8kv_split_partials_gfx942_jit(*args)


def _bench():
    from aiter.test_common import run_perftest

    if not _gfx942_ready():
        raise SystemExit("bench needs a gfx942 GPU")
    op.warm_up_mla_sparse_v41_fp8kv_gfx942()
    heads, topk, window = 16, 512, 128
    pool = 65536
    scale = DIM**-0.5
    print(
        "Triton 5-vs-6 crossover is measured against ATOM on a gfx942 GPU; "
        "this bench reports AITER split_partials GPU kernel time (run_perftest) "
        "and end-to-end host wall-clock latency over back-to-back calls."
    )
    for tokens in (1, 2, 4, 5, 6, 8, 16, 32, 64, 80):
        query = torch.randn(tokens, heads, DIM, device="cuda").bfloat16()
        prefix = _quantize_mxfp8(torch.randn(pool, DIM, device="cuda"))
        extend = _quantize_mxfp8(torch.randn(pool, DIM, device="cuda"))
        prefix_idx = torch.randint(
            0, pool, (tokens * topk,), device="cuda", dtype=torch.int32
        )
        extend_idx = torch.randint(
            0, pool, (tokens * window,), device="cuda", dtype=torch.int32
        )
        prefix_ptr = torch.arange(
            0, (tokens + 1) * topk, topk, device="cuda", dtype=torch.int32
        )
        extend_ptr = torch.arange(
            0, (tokens + 1) * window, window, device="cuda", dtype=torch.int32
        )
        avg_keys = topk + window
        splits = op.mla_sparse_v41_fp8kv_gfx942_num_splits(tokens, avg_keys)
        rows = tokens * splits * heads
        acc = torch.empty(rows, DIM, device="cuda")
        ml = torch.empty(rows, 2, device="cuda")

        def launch(
            q,
            pdata,
            pscale,
            pidx,
            pptr,
            edata,
            escale,
            eidx,
            eptr,
            part_acc,
            part_ml,
            n_splits=splits,
        ):
            return op.mla_sparse_v41_fp8kv_split_partials_gfx942(
                q,
                pdata,
                pscale,
                pidx,
                pptr,
                edata,
                escale,
                eidx,
                eptr,
                scale,
                n_splits,
                part_acc,
                part_ml,
            )

        call_args = (
            query,
            prefix[0],
            prefix[1],
            prefix_idx,
            prefix_ptr,
            extend[0],
            extend[1],
            extend_idx,
            extend_ptr,
            acc,
            ml,
        )
        _, kernel_us = run_perftest(launch, *call_args)
        for _ in range(20):
            launch(*call_args)
        torch.cuda.synchronize()
        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            launch(*call_args)
        torch.cuda.synchronize()
        e2e_us = (time.perf_counter() - t0) * 1e6 / iters
        print(
            f"tokens={tokens} splits={splits} avg_keys={avg_keys} "
            f"kernel_us={kernel_us:.3f} e2e_us={e2e_us:.3f}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parsed, rest = parser.parse_known_args()
    if parsed.bench:
        _bench()
    else:
        raise SystemExit(pytest.main([__file__, *rest]))
