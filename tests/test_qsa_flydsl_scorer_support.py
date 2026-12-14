# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The support query of the FlyDSL QSA scorer -- no GPU needed.

`qsa_paged_mqa_logits` picks the FlyDSL scorer for >256-row prefill calls, but
the kernel also hard-codes 4 x 128 index heads, a compress ratio of 4 and a
16-group page, and raises on anything else. Callers now ask
`qsa_flydsl_layout.supports` instead of restating those constants, so the
query has to answer exactly what the kernel accepts.

The checks below invent tensors: `supports` reads shapes, dtypes, strides and
the page-table row count, never data, so nothing here needs a device.
op_tests/test_flydsl_qsa_paged_mqa_logits.py exercises the kernel itself.
"""

import pytest

pytest.importorskip("flydsl", reason="the QSA scorer is built with FlyDSL")

import torch

from aiter.ops.flydsl.kernels.mqa_logits import qsa_flydsl_layout as layout

ROWS, PAGES, TABLE_WIDTH = 257, 8, 4


def _geometry(heads=4, dim=128, page=16, ratio=4):
    """A call of the geometry the kernel serves, as `supports` reads it."""
    q = torch.zeros(ROWS, heads, dim, dtype=torch.bfloat16)
    cache = torch.zeros(PAGES, page, 1, dim, dtype=torch.bfloat16)
    table = torch.zeros(2, TABLE_WIDTH, dtype=torch.int32)
    return q, cache, table, ratio


def test_the_geometry_the_kernel_serves_is_supported():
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
def test_other_geometries_are_refused(geometry):
    assert not layout.supports(*_geometry(**geometry))


def test_the_query_answers_what_the_kernel_enforces():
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


def test_non_bf16_caches_are_refused():
    """FP8 / MXFP4 index caches belong to the Triton scorers."""
    q, cache, table, ratio = _geometry()
    assert not layout.supports(q.float(), cache.float(), table, ratio)
    assert not layout.supports(q, cache.float(), table, ratio)


def test_a_non_contiguous_q_is_refused():
    """The kernel addresses Q as a flat [tokens, 4, 128] run, so a strided
    view of the same shape must not be reported as served."""
    q, cache, table, ratio = _geometry()
    wider = torch.zeros(ROWS, 4, 256, dtype=torch.bfloat16)
    strided = wider[:, :, 1::2]
    assert strided.shape == q.shape and not strided.is_contiguous()
    assert not layout.supports(strided, cache, table, ratio)
