# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""EP8 / EP4 DeepSeek-V4.1-Flash per-bucket small-input knob tables -- no GPU needed.

The tables (_V41_FLASH_EP8_SMALL_KNOBS, _V41_FLASH_EP4_SMALL_KNOBS) set only knobs that change neither what the
ranks of a launch exchange nor what a tile computes, apply to A8W4 on their own layout only, and keep every
bucket of a layout on one launch protocol. The multi-GPU check that the outputs are those of the configs without
them, bit for bit, is op_tests/multigpu_tests/test_mega_moe_v41.py --check tables (8 and 4 ranks).
"""

from contextlib import contextmanager

import pytest

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")

import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    FUSED_TOKEN_BUCKETS,
    select_fused_config,
)

SHAPES = {
    "ep8": {
        "world_size": 8,
        "experts_per_rank": 48,
        "model_dim": 5120,
        "inter_dim": 2304,
    },
    "ep4": {
        "world_size": 4,
        "experts_per_rank": 96,
        "model_dim": 5120,
        "inter_dim": 2304,
    },
}
TABLES = {"ep8": "_V41_FLASH_EP8_SMALL_KNOBS", "ep4": "_V41_FLASH_EP4_SMALL_KNOBS"}
# Knobs a table may set: scheduling, grid, cache policy and the GEMM2 epilogue / early exit.
ALLOWED = {
    "stage1": {"grid_mult", "num_dispatch_cu", "b_nt"},
    "fused_stage1": {"g2_epi_lean", "head_uniform", "en_order"},
    "fused_stage2": {"early_k"},
}


@contextmanager
def _without_tables():
    saved = {name: getattr(cfg, name) for name in TABLES.values()}
    for name in saved:
        setattr(cfg, name, {})
    cfg._fused_config.cache_clear()
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(cfg, name, value)
        cfg._fused_config.cache_clear()


def _buckets(mtpr):
    return [b for b in FUSED_TOKEN_BUCKETS if b <= mtpr]


@pytest.mark.parametrize("layout", sorted(TABLES))
def test_tables_set_only_schedule_knobs(layout):
    table = getattr(cfg, TABLES[layout])
    assert table
    for bucket, entry in table.items():
        assert bucket in FUSED_TOKEN_BUCKETS and bucket <= cfg.SMALL_M_MAX_MTPR, bucket
        for group, knobs in entry.items():
            assert set(knobs) <= ALLOWED[group], (bucket, group, knobs)
        assert 0 <= entry.get("fused_stage1", {}).get("en_order", 0) < 8


@pytest.mark.parametrize("mtpr", (256, 512))
@pytest.mark.parametrize("layout", sorted(TABLES))
def test_tables_change_only_their_buckets_and_knobs(layout, mtpr):
    shape = SHAPES[layout]
    table = getattr(cfg, TABLES[layout])
    with _without_tables():
        base = {b: select_fused_config(b, mtpr, **shape) for b in _buckets(mtpr)}
    for bucket in _buckets(mtpr):
        tuned = select_fused_config(bucket, mtpr, **shape)
        entry = table.get(bucket)
        if entry is None:
            assert tuned == base[bucket], bucket
            continue
        for group in ("stage1", "fused_stage1", "fused_stage2"):
            a, b = getattr(base[bucket], group), getattr(tuned, group)
            for field in type(a).__dataclass_fields__:
                expect = entry.get(group, {}).get(field, getattr(a, field))
                assert getattr(b, field) == expect, (bucket, group, field)
        assert tuned.stage2 == base[bucket].stage2, bucket
        assert tuned.p2p_quant == base[bucket].p2p_quant, bucket


@pytest.mark.parametrize("mtpr", (256, 512))
@pytest.mark.parametrize("layout", sorted(TABLES))
def test_buckets_share_one_protocol(layout, mtpr):
    protocols = set()
    for bucket in _buckets(mtpr):
        k = select_fused_config(bucket, mtpr, **SHAPES[layout]).fused_stage1
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
                k.bf16_rows_always,
            )
        )
    assert protocols == {(True, True, 4, False)}


def test_tables_are_a8w4_and_their_layouts_only():
    """A4W4, EP2 V4.1-Flash and V4-Pro keep the configs without the tables."""
    others = [
        dict(SHAPES["ep8"], quant="a4w4"),
        dict(SHAPES["ep4"], quant="a4w4"),
        {
            "world_size": 2,
            "experts_per_rank": 192,
            "model_dim": 5120,
            "inter_dim": 2304,
        },
        {},
    ]
    for mtpr in (256, 512):
        with _without_tables():
            base = [
                {b: select_fused_config(b, mtpr, **shape) for b in _buckets(mtpr)}
                for shape in others
            ]
        for shape, configs in zip(others, base):
            for bucket in _buckets(mtpr):
                assert select_fused_config(bucket, mtpr, **shape) == configs[bucket], (
                    shape,
                    bucket,
                )


def test_kernel_knobs_pass_new_knobs_only_when_set():
    """Configs without bf16_rows_always / en_order keep their kernels' factory arguments (and cache keys)."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import _kernel_knobs

    with _without_tables():
        plain = _kernel_knobs(select_fused_config(64, 512, **SHAPES["ep8"]))
    assert "en_order" not in plain and "bf16_rows_always" not in plain
    tuned = _kernel_knobs(select_fused_config(64, 512, **SHAPES["ep8"]))
    assert tuned["en_order"] == 7 and "bf16_rows_always" not in tuned
    draft = _kernel_knobs(
        select_fused_config(
            64, 512, world_size=8, experts_per_rank=16, model_dim=5120, inter_dim=2304
        )
    )
    assert draft["bf16_rows_always"] is True and "en_order" not in draft
