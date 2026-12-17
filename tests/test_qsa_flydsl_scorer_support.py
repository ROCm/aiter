# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The support query of the FlyDSL QSA scorer -- no GPU needed.

`qsa_paged_mqa_logits` picks the FlyDSL scorer for >256-row prefill calls, but
the kernel also hard-codes 4 x 128 index heads, a compress ratio of 4 and a
16-group page, and raises on anything else. Callers now ask
`qsa_flydsl_layout.supports` instead of restating those constants, so the
query has to answer exactly what the kernel accepts.

The checks below use CPU tensors: `supports` reads shapes, dtypes, strides and
the page-table row count, never data. The dispatcher tests use the real support
query and replace only backend execution. Optional GPU imports are isolated to
private module instances, never installed in `sys.modules`.
op_tests/test_flydsl_qsa_paged_mqa_logits.py exercises the kernel itself.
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
    "geometry, expected_backend",
    [
        ({}, "flydsl"),
        ({"heads": 8}, "triton"),
        ({"dim": 64}, "triton"),
        ({"ratio": 2}, "triton"),
    ],
    ids=["supported", "8-heads", "dim-64", "ratio-2"],
)
def test_dispatches_large_prefill_by_kernel_support(
    dispatcher, monkeypatch, geometry, expected_backend
):
    """Exercise the public dispatcher, not just its support-query helper.

    At 257 rows, removing only the _flydsl_scores gate must route the unsupported
    calls to the wrong backend and fail, while served geometries stay accelerated.
    """
    q, cache, _, ratio = _geometry(**geometry)
    table = torch.zeros(2, TABLE_WIDTH, dtype=torch.int32)
    token_to_request = torch.zeros(ROWS, dtype=torch.int32)
    query_positions = torch.arange(ROWS, dtype=torch.int32)
    context_lens = torch.full((2,), ROWS, dtype=torch.int32)
    columns = TABLE_WIDTH * cache.shape[1]
    called = []

    def flydsl_kernel(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        ratio,
        divisor,
        logits,
        visible_groups,
        row_starts,
    ):
        called.append("flydsl")
        logits.fill_(7)
        visible_groups.fill_(2)

    def triton_kernel(*args, **kwargs):
        called.append("triton")
        return (
            torch.full((ROWS, columns), -7.0, dtype=torch.float32),
            torch.full((ROWS,), 3, dtype=torch.int32),
        )

    monkeypatch.setattr(dispatcher, "qsa_paged_mqa_logits_flydsl", flydsl_kernel)
    monkeypatch.setattr(dispatcher, "_triton_qsa_paged_mqa_logits", triton_kernel)
    logits, visible_groups = dispatcher.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        token_to_request,
        query_positions,
        context_lens,
        compress_ratio=ratio,
        allow_flydsl=True,
    )

    assert called == [expected_backend]
    assert logits.shape == (ROWS, columns)
    assert logits.dtype == torch.float32
    assert visible_groups.shape == (ROWS,)
    assert visible_groups.dtype == torch.int32
    expected_logit, expected_visible = (
        (7, 2) if expected_backend == "flydsl" else (-7, 3)
    )
    assert torch.all(logits == expected_logit)
    assert torch.all(visible_groups == expected_visible)
