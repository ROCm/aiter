# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Metadata-only support checks for the FlyDSL QSA scorer -- no GPU needed.

The real backend geometry query and kernel validation share one authority.
The public capability query adds the dispatcher's page-table stride policy,
not another copy of the geometry rules. Optional GPU imports are isolated to
private module instances, never installed in ``sys.modules``.

These CPU tests do not claim numerical or GPU dispatch correctness. Real
public-dispatch/backend comparisons, including strided page-table fallback,
live in ``op_tests/test_flydsl_qsa_paged_mqa_logits.py``.
"""

import builtins
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _unexpected_kernel(*args, **kwargs):
    raise AssertionError("a CPU dispatch test tried to execute a GPU kernel")


def _load_cpu_module(relative_path, imports):
    """Load real host code with a module-local GPU import boundary.

    Like conftest's standalone plugin loader, avoid importing aiter/__init__.
    Unlike a sys.modules stand-in, this cannot leak into other collected tests,
    including on a GPU worker with an already-imported, built AITER.
    """
    path = Path(__file__).resolve().parents[1] / relative_path
    name = ".".join(Path(relative_path).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)

    def cpu_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in imports:
            imported = imports[name]
            if imported is None:
                raise ImportError(f"unused GPU backend: {name}")
            return imported
        return builtins.__import__(name, globals, locals, fromlist, level)

    module.__dict__["__builtins__"] = dict(vars(builtins), __import__=cpu_import)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def layout():
    # Only decorators/annotations are needed to define the unexecuted kernels.
    compiler = SimpleNamespace(kernel=lambda **kw: lambda fn: fn, jit=lambda fn: fn)
    expr = SimpleNamespace(
        Tensor=torch.Tensor, Int32=int, Constexpr=list, Stream=object
    )
    flydsl = SimpleNamespace(compiler=compiler, expr=expr)
    return _load_cpu_module(
        "aiter/ops/flydsl/kernels/mqa_logits/qsa_flydsl_layout.py",
        {
            "flydsl.compiler": flydsl,
            "flydsl.expr": flydsl,
            "flydsl.compiler.protocol": SimpleNamespace(dsl_size_of=_unexpected_kernel),
            "tensor_shim": SimpleNamespace(_run_compiled=_unexpected_kernel),
        },
    )


@pytest.fixture
def dispatcher(layout):
    # Keep the real supports() wired through qsa.py's import, not a mocked
    # answer or a reimplementation of the dispatch condition under test.
    triton = SimpleNamespace(
        FP4_GROUP=32,
        FP8_DTYPE=torch.uint8,
        FP8_MAX=None,
        qsa_cache_row_layout=_unexpected_kernel,
        qsa_expand_block_indices=_unexpected_kernel,
        qsa_sparse_paged_gqa=_unexpected_kernel,
        qsa_store_quantized_rows=_unexpected_kernel,
        qsa_paged_mqa_logits=_unexpected_kernel,
    )
    return _load_cpu_module(
        "aiter/ops/qsa.py",
        {
            "aiter.jit.utils.chip_info": SimpleNamespace(
                get_gfx_runtime=lambda: "gfx942"
            ),
            "aiter.ops.topk": SimpleNamespace(top_k_per_row_prefill=_unexpected_kernel),
            "aiter.ops.triton.attention.qsa": triton,
            "aiter.ops.flydsl.kernels.mqa_logits.qsa_flydsl_layout": layout,
            "aiter.ops.flydsl.qsa_sparse_prefill": None,
        },
    )


ROWS, PAGES, TABLE_WIDTH = 257, 8, 4


def _geometry(heads=4, dim=128, page=16, ratio=4):
    """A call of the geometry the kernel serves, as `supports` reads it."""
    q = torch.zeros(ROWS, heads, dim, dtype=torch.bfloat16)
    cache = torch.zeros(PAGES, page, 1, dim, dtype=torch.bfloat16)
    table = torch.zeros(2, TABLE_WIDTH, dtype=torch.int32)
    return q, cache, table, ratio


def test_the_geometry_the_kernel_serves_is_supported(layout):
    assert layout.supports(*_geometry())


@pytest.mark.parametrize(
    "geometry",
    [
        {"heads": 8},
        {"heads": 2},
        {"dim": 64},
        {"ratio": 2},
        {"ratio": 8},
        # A 32-token KV block at ratio 2 also scores a 16-group page.
        {"page": 32},
        {"page": 8},
    ],
    ids=["8-heads", "2-heads", "dim-64", "ratio-2", "ratio-8", "page-32", "page-8"],
)
def test_other_geometries_are_refused(layout, geometry):
    assert not layout.supports(*_geometry(**geometry))


def test_the_query_answers_what_the_kernel_enforces(layout):
    """Not a second opinion: `_check_supported` is the authority, so on every
    one of these geometries the query and the raise must agree."""
    for geometry in (
        {},
        {"heads": 8},
        {"heads": 2},
        {"dim": 64},
        {"ratio": 2},
        {"ratio": 8},
        {"page": 32},
        {"page": 8},
    ):
        q, cache, table, ratio = _geometry(**geometry)
        supported = layout.supports(q, cache, table, ratio)
        # Sized so only the geometry can raise, not the buffer limits.
        columns = TABLE_WIDTH * cache.shape[1]
        if supported:
            layout._check_supported(q, cache, table, ratio, columns)
        else:
            with pytest.raises(ValueError):
                layout._check_supported(q, cache, table, ratio, columns)


def test_non_bf16_caches_are_refused(layout):
    """FP8 / MXFP4 index caches belong to the Triton scorers."""
    q, cache, table, ratio = _geometry()
    assert not layout.supports(q.float(), cache.float(), table, ratio)
    assert not layout.supports(q, cache.float(), table, ratio)


def test_a_non_contiguous_q_is_refused(layout):
    """The kernel addresses Q as a flat [tokens, 4, 128] run, so a strided
    view of the same shape must not be reported as served."""
    q, cache, table, ratio = _geometry()
    wider = torch.zeros(ROWS, 4, 256, dtype=torch.bfloat16)
    strided = wider[:, :, 1::2]
    assert strided.shape == q.shape and not strided.is_contiguous()
    assert not layout.supports(strided, cache, table, ratio)


@pytest.mark.parametrize(
    "geometry",
    [{}, {"heads": 8}, {"dim": 64}, {"ratio": 2}, {"page": 8}],
    ids=["supported", "8-heads", "dim-64", "ratio-2", "page-8"],
)
def test_public_capability_uses_backend_geometry(dispatcher, layout, geometry):
    inputs = _geometry(**geometry)
    supported = dispatcher.qsa_paged_mqa_logits_supports_flydsl(*inputs)
    assert supported == layout.supports(*inputs)


def test_public_capability_keeps_strided_page_tables_on_triton(dispatcher, layout):
    q, cache, table, ratio = _geometry()
    wider = torch.zeros(table.shape[0], table.shape[1] * 2, dtype=table.dtype)
    strided = wider[:, ::2]
    assert strided.shape == table.shape and strided.stride(1) == 2
    # The backend itself can copy this layout, but the public dispatcher must
    # retain its narrower policy rather than introducing an implicit copy.
    assert layout.supports(q, cache, strided, ratio)
    supported = dispatcher.qsa_paged_mqa_logits_supports_flydsl(
        q, cache, strided, ratio
    )
    assert not supported


def test_public_capability_reports_missing_backend(dispatcher, monkeypatch):
    monkeypatch.setattr(dispatcher, "_HAS_FLYDSL", False)
    q, cache, table, ratio = _geometry()
    assert not dispatcher.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, ratio)
    assert not dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio).supports(
        q, table
    )


def test_public_capability_is_not_the_large_prefill_policy(dispatcher):
    q, cache, table, ratio = _geometry()
    assert dispatcher.qsa_paged_mqa_logits_supports_flydsl(q[:1], cache, table, ratio)


def test_public_dispatch_falls_back_to_triton_past_buffer_limit(
    dispatcher, monkeypatch
):
    """Over-2-GiB logits or cache fall through to Triton instead of raising."""
    triton_calls = []

    def fake_triton(*args, **kwargs):
        triton_calls.append((args, kwargs))
        return "triton-logits", "triton-visible"

    monkeypatch.setattr(dispatcher, "_triton_qsa_paged_mqa_logits", fake_triton)
    monkeypatch.setattr(dispatcher, "qsa_paged_mqa_logits_flydsl", _unexpected_kernel)

    q, cache, _, ratio = _geometry()
    columns = (2**31 - 1) // (ROWS * 4) + 1
    table = torch.empty(
        1, -(-columns // cache.shape[1]), dtype=torch.int32, device="meta"
    )
    out = dispatcher.qsa_paged_mqa_logits(
        q.to("meta"),
        cache.to("meta"),
        table,
        torch.empty(ROWS, dtype=torch.int32, device="meta"),
        torch.empty(ROWS, dtype=torch.int32, device="meta"),
        torch.empty(1, dtype=torch.int32, device="meta"),
        compress_ratio=ratio,
        max_columns=columns,
        allow_flydsl=True,
    )
    assert out == ("triton-logits", "triton-visible")
    assert len(triton_calls) == 1

    huge_cache = torch.empty(524288, 16, 1, 128, dtype=q.dtype, device="meta")
    small_table = torch.empty(1, 4, dtype=torch.int32, device="meta")
    out = dispatcher.qsa_paged_mqa_logits(
        q.to("meta"),
        huge_cache,
        small_table,
        torch.empty(ROWS, dtype=torch.int32, device="meta"),
        torch.empty(ROWS, dtype=torch.int32, device="meta"),
        torch.empty(1, dtype=torch.int32, device="meta"),
        compress_ratio=ratio,
        allow_flydsl=True,
    )
    assert out == ("triton-logits", "triton-visible")
    assert len(triton_calls) == 2


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_public_capability_includes_simulated_gpu(dispatcher, monkeypatch, arch):
    monkeypatch.setattr(dispatcher, "get_gfx_runtime", lambda: arch)
    q, cache, table, ratio = _geometry()
    expected = arch != "gfx1250"
    assert (
        dispatcher.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, ratio)
        is expected
    )
    assert (
        dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio).supports(q, table)
        is expected
    )


def test_binding_reuses_static_geometry_and_rejects_changed_abi(
    dispatcher, monkeypatch
):
    q, cache, table, ratio = _geometry()
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    monkeypatch.setattr(dispatcher, "_flydsl_geometry_problem", _unexpected_kernel)
    assert scorer.supports(q[:1], table)
    assert scorer.supports(q[:256], table)
    assert not scorer.supports(q.float(), table)
    assert not scorer.supports(q.to("meta"), table)
    assert not scorer.supports(torch.empty(257, 8, 64, dtype=q.dtype), table)
    assert not scorer.supports(q[::2], table)
    assert not scorer.supports(q, torch.empty(2, 8, dtype=table.dtype)[:, ::2])
    # A rejected ABI must not touch outputs or enter a backend, even when called.
    assert scorer(q.float(), table, None, None, None, 1.0, None, None) is False


def test_binding_does_not_retain_query(dispatcher):
    import weakref

    q, cache, _, ratio = _geometry()
    query_ref = weakref.ref(q)
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    del q
    assert query_ref() is None
    assert scorer.cache is cache


def test_binding_refuses_past_buffer_limits(dispatcher, monkeypatch):
    monkeypatch.setattr(dispatcher, "_flydsl_launch", _unexpected_kernel)
    q = torch.empty(257, 4, 128, dtype=torch.bfloat16, device="meta")
    cache = torch.empty(524288, 16, 1, 128, dtype=q.dtype, device="meta")
    table = torch.empty(1, 4, dtype=torch.int32, device="meta")
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, 4)
    rows = torch.empty(257, dtype=torch.int32, device="meta")
    assert (
        scorer(
            q,
            table,
            rows,
            rows,
            rows[:1],
            7.0,
            torch.empty(257, 16, dtype=torch.float32, device="meta"),
            rows,
            rows,
        )
        is False
    )
    small_cache = torch.empty(8, 16, 1, 128, dtype=q.dtype, device="meta")
    scorer_small = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, small_cache, 4)
    columns = (2**31 - 1) // (257 * 4) + 1
    wide_table = torch.empty(1, -(-columns // 16), dtype=torch.int32, device="meta")
    assert (
        scorer_small(
            q,
            wide_table,
            rows,
            rows,
            rows[:1],
            7.0,
            torch.empty(257, columns, dtype=torch.float32, device="meta"),
            rows,
            rows,
        )
        is False
    )


def test_releasing_binding_releases_old_cache(dispatcher):
    import weakref

    q, cache, _, ratio = _geometry()
    cache_ref = weakref.ref(cache)
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    del cache
    assert cache_ref() is not None
    del scorer
    assert cache_ref() is None


@pytest.mark.parametrize("shape", [(128,), (4, 128)])
def test_public_query_and_binding_safely_refuse_invalid_q_rank(dispatcher, shape):
    _, cache, table, ratio = _geometry()
    q = torch.empty(shape, dtype=torch.bfloat16)
    assert not dispatcher.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, ratio)
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    assert not scorer.supports(q, table)
    assert scorer(q, table, None, None, None, 7.0, None, None) is False


def test_strided_prototype_does_not_cache_dynamic_layout_rejection(
    dispatcher, monkeypatch
):
    q, cache, table, ratio = _geometry()
    strided = q[::2]
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(strided, cache, ratio)
    monkeypatch.setattr(dispatcher, "_flydsl_geometry_problem", _unexpected_kernel)
    assert not scorer.supports(strided, table)
    assert scorer.supports(q, table)


def test_boolean_capability_does_not_construct_a_binding(dispatcher, monkeypatch):
    monkeypatch.setattr(
        dispatcher, "bind_qsa_paged_mqa_logits_flydsl", _unexpected_kernel
    )
    assert dispatcher.qsa_paged_mqa_logits_supports_flydsl(*_geometry())


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("public_dispatch", [False, True])
def test_valid_host_metadata_never_enters_gpu_launch(
    dispatcher, device, public_dispatch, monkeypatch
):
    q, cache, table, ratio = _geometry()
    q, cache, table = (tensor.to(device) for tensor in (q, cache, table))
    rows = torch.empty(ROWS, dtype=torch.int32, device=device)
    contexts = torch.empty(table.shape[0], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="launch requires CUDA Q"):
        if public_dispatch:
            monkeypatch.setattr(
                dispatcher, "bind_qsa_paged_mqa_logits_flydsl", _unexpected_kernel
            )
            dispatcher.qsa_paged_mqa_logits(
                q,
                cache,
                table,
                rows,
                rows,
                contexts,
                compress_ratio=ratio,
                max_columns=16,
                allow_flydsl=True,
            )
        else:
            scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
            assert scorer.supports(q, table)
            scorer(
                q,
                table,
                rows,
                rows,
                contexts,
                7.0,
                torch.empty(ROWS, 16, device=device),
                rows,
                rows,
            )


@pytest.mark.parametrize("table_columns", [0, 4])
def test_binding_refuses_empty_outputs_without_touching_metadata(
    dispatcher, table_columns
):
    q, cache, _, ratio = _geometry()
    table = torch.empty(1, table_columns, dtype=torch.int32)
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    requests = torch.zeros(ROWS, dtype=torch.int32)
    positions = torch.arange(ROWS, dtype=torch.int32)
    contexts = torch.tensor([ROWS], dtype=torch.int32)
    visible = torch.full((ROWS,), -7, dtype=torch.int32)
    starts = torch.full((ROWS,), -11, dtype=torch.int32)
    assert (
        scorer(
            q,
            table,
            requests,
            positions,
            contexts,
            7.0,
            torch.empty(ROWS, 0, dtype=torch.float32),
            visible,
            starts,
        )
        is False
    )
    assert torch.equal(visible, torch.full_like(visible, -7))
    assert torch.equal(starts, torch.full_like(starts, -11))


def test_stacked_decode_stays_on_triton_even_when_allow_flydsl_true(
    dispatcher, monkeypatch
):
    triton_calls = []

    def fake_triton(*args, **kwargs):
        triton_calls.append(kwargs)
        return "triton-logits", "triton-visible"

    monkeypatch.setattr(dispatcher, "_triton_qsa_paged_mqa_logits", fake_triton)
    monkeypatch.setattr(dispatcher, "qsa_paged_mqa_logits_flydsl", _unexpected_kernel)

    q, cache, table, ratio = _geometry()
    rows = torch.zeros(ROWS, dtype=torch.int32)
    contexts = torch.zeros(table.shape[0], dtype=torch.int32)
    out = dispatcher.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        rows,
        rows,
        contexts,
        compress_ratio=ratio,
        allow_flydsl=True,
        stacked_decode=True,
    )
    assert out == ("triton-logits", "triton-visible")
    assert len(triton_calls) == 1 and triton_calls[0]["stacked_decode"] is True


def test_binding_refuses_mismatched_devices_and_non_integer_table(dispatcher):
    q, cache, table, ratio = _geometry()
    # Cache on another device than Q.
    bad_cache_scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(
        q, cache.to("meta"), ratio
    )
    assert not bad_cache_scorer.supports(q, table)
    # Page table on another device or non-integer dtype.
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    assert not scorer.supports(q, table.to("meta"))
    assert not scorer.supports(q, table.float())


def test_binding_refuses_invalid_output_buffers(dispatcher, monkeypatch):
    monkeypatch.setattr(dispatcher, "_flydsl_launch", _unexpected_kernel)
    q, cache, table, ratio = _geometry()
    scorer = dispatcher.bind_qsa_paged_mqa_logits_flydsl(q, cache, ratio)
    rows = torch.zeros(ROWS, dtype=torch.int32)
    contexts = torch.zeros(table.shape[0], dtype=torch.int32)
    # Strided logits slice (e.g., workspace[:, :columns]) must be refused.
    strided_logits = torch.zeros(ROWS, 32, dtype=torch.float32)[:, :16]
    assert not strided_logits.is_contiguous()
    assert (
        scorer(q, table, rows, rows, contexts, 7.0, strided_logits, rows, rows) is False
    )
    # Wrong row count or dtype on logits.
    assert (
        scorer(
            q,
            table,
            rows,
            rows,
            contexts,
            7.0,
            torch.zeros(ROWS + 1, 16, dtype=torch.float32),
            rows,
            rows,
        )
        is False
    )
    assert (
        scorer(
            q,
            table,
            rows,
            rows,
            contexts,
            7.0,
            torch.zeros(ROWS, 16, dtype=torch.bfloat16),
            rows,
            rows,
        )
        is False
    )
    # Strided / wrong-length visible_groups or row_starts.
    valid_logits = torch.zeros(ROWS, 16, dtype=torch.float32)
    strided_vec = torch.zeros(ROWS * 2, dtype=torch.int32)[::2]
    assert (
        scorer(q, table, rows, rows, contexts, 7.0, valid_logits, strided_vec, rows)
        is False
    )
    assert (
        scorer(q, table, rows, rows, contexts, 7.0, valid_logits, rows, strided_vec)
        is False
    )
    assert (
        scorer(q, table, rows, rows, contexts, 7.0, valid_logits, rows[:-1], rows)
        is False
    )
