# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Lookup of Qwen3.8-Flash-Next's A8W4 prefill tiles (from 1025 tokens on).

No GPU: ``GPU_ARCHS`` and ``CU_NUM`` stand in for the device.
"""

import os
from pathlib import Path

os.environ.setdefault("GPU_ARCHS", "gfx1250")
os.environ.setdefault("CU_NUM", "256")

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped
from aiter.ops.flydsl.kernels.moe_herd_route_psum import HERD_ROUTE_BLOCK

FP8 = torch.float8_e4m3fn


@pytest.fixture(autouse=True, params=["merged tables", "another model's table"])
def tables(request, monkeypatch, tmp_path):
    """The rows must not depend on the tables aiter merges, nor on
    AITER_CONFIG_GROUPED_FMOE, which SGLang sets to its own file for another model."""
    if request.param == "merged tables":
        monkeypatch.delenv("AITER_CONFIG_GROUPED_FMOE", raising=False)
    else:
        with open(grouped._QWEN38_PREFILL_CSV) as f:
            columns = f.readline()
        other = tmp_path / "other_model_fmoe.csv"
        other.write_text(columns)
        monkeypatch.setenv("AITER_CONFIG_GROUPED_FMOE", str(other))
    monkeypatch.setattr(grouped, "get_gfx", lambda: "gfx1250")
    caches = (
        grouped._find_grouped_config,
        grouped._qwen38_prefill_rows,
        grouped._qwen38_prefill_row,
    )
    grouped._GROUPED_CONFIG_CACHE.clear()
    for cache in caches:
        cache.cache_clear()
    yield
    grouped._GROUPED_CONFIG_CACHE.clear()
    for cache in caches:
        cache.cache_clear()


def tiles(tokens, inter_dim, topk=11, q_dtype_a=FP8):
    return grouped.resolve_tdm_tiles(
        csv_token_count=tokens,
        split_m=None,
        model_dim=2560,
        inter_dim=inter_dim,
        experts=513,
        topk=topk,
        activation=ActivationType.Silu,
        dtype=dtypes.bf16,
        q_dtype_a=q_dtype_a,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=False,
    )


@pytest.mark.parametrize("inter_dim", [640, 768])
def test_rows_from_1025_tokens(inter_dim):
    for tokens in (257, 512, 1024):
        # The decode table may serve these; the prefill rows must not.
        assert not tiles(tokens, inter_dim)[1].get("persistent_lookahead")
    for tokens, token in (
        (1025, 2048),
        (2048, 2048),
        (3001, 4096),
        (8192, 8192),
        (8193, 16384),
        (16384, 16384),
        (20000, 16384),
    ):
        row, kw = tiles(tokens, inter_dim)
        assert int(row["token"]) == token
        for n, k, end in ((2 * inter_dim, 2560, ""), (2560, inter_dim, "2")):
            assert n % kw["tile_n" + end] == 0 and k % 128 == 0
            assert kw["persistent_workers" + end] > 0
            assert kw["persistent_lookahead" + end] in (1, 2, 3)
        assert kw["packed_expert_map"] == 1
        assert max(kw["tile_m"], kw["tile_m2"]) % min(kw["tile_m"], kw["tile_m2"]) == 0


def test_other_calls_take_no_row():
    # A merged table may hold a row for them, but none of these.
    for call in (
        dict(inter_dim=512),
        dict(inter_dim=640, topk=10),
        dict(inter_dim=640, q_dtype_a=dtypes.fp4x2),
    ):
        assert not tiles(4096, **call)[1].get("persistent_lookahead")


@pytest.mark.parametrize(
    "name,value",
    [
        ("AITER_TDM_TILE_M", "64"),
        ("AITER_TDM_TILE_K2", "128"),
        ("AITER_TDM_NUM_BUFFERS", "2"),
        ("AITER_TDM_N_WARP2", "4"),
        ("AITER_GROUPED_GEMM_AS_PROLOGUE", "1"),
        ("AITER_TDM_NEXT_STAGE_PREFETCH", "1"),
        ("AITER_FLYDSL_PLANAR_LDS", "1"),
        ("AITER_FLYDSL_MXFP4_CLUSTER_N", "2"),
    ],
)
def test_an_override_takes_no_row(monkeypatch, name, value):
    """A row's knobs only fit together: a sweep starts from the default tiles."""
    monkeypatch.setenv(name, value)
    for tokens in (2048, 16384):
        assert not tiles(tokens, 640)[1].get("persistent_lookahead2")
    monkeypatch.setenv(name, "" if "_TDM_" in name else "0")
    assert tiles(16384, 640)[1]["persistent_lookahead2"] == 3


@pytest.mark.parametrize("inter_dim", [640, 768])
def test_herd_calls_take_no_row(inter_dim):
    """HERD's route builds no expert map to look ahead in, so the rows must start above
    the most tokens it takes."""
    assert not tiles(HERD_ROUTE_BLOCK, inter_dim)[1].get("persistent_lookahead")
    assert tiles(HERD_ROUTE_BLOCK + 1, inter_dim)[1]["persistent_lookahead"]


def test_table_stays_out_of_the_merged_ones():
    """The merge takes every model_configs/*tuned_grouped_fmoe*.csv."""
    assert Path(grouped._QWEN38_PREFILL_CSV).is_file()
    assert "tuned_grouped_fmoe" not in grouped._QWEN38_PREFILL_CSV
