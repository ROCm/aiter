# SPDX-License-Identifier: MIT
"""CPU checks for paired MegaMoEInternode tuning and SDMA queue fallback."""

import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture
def cfg(monkeypatch):
    # The selectors use only the standard library. Avoid importing the GPU runtime.
    kernels = Path(__file__).resolve().parents[1] / "aiter/ops/flydsl/kernels"
    path = kernels / "mega_moe_internode/mega_moe_internode_config.py"
    spec = importlib.util.spec_from_file_location("mmi_config_under_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("requested_bm", [0, 32])
def test_sdma_fallback_matches_direct_xgmi(cfg, buffered, requested_bm):
    shape = {
        "stage1": {"gemm1_tile_m": 128, "split_local": 1},
        "mtpr": 2048 if buffered else 1024,
        "topk": 6,
        "local_experts": 24,
        "world_size": 16,
        "gpus_per_node": 8,
        "buffered": buffered,
    }
    row = {
        "intra_comm": "sdma",
        "gemm2_bm": requested_bm,
        "gemm2_bn": 128,
        "gemm2_cu": 0,
    }
    requested = cfg.build_stage2_plan(row, allow_sdma=True, **shape)
    fallback = cfg.build_stage2_plan(row, allow_sdma=False, **shape)
    direct = cfg.build_stage2_plan(
        dict(row, intra_comm="xgmi"), allow_sdma=True, **shape
    )
    assert requested.sdma and requested.bm == (requested_bm or 128)
    assert requested.p1dyn == 0
    assert fallback == direct
    assert not fallback.sdma and fallback.bm == (requested_bm or 64)
    assert fallback.p1dyn == cfg.P1DYN_DEFAULT


def test_paired_selection_uses_one_row(cfg, monkeypatch, tmp_path):
    table = tmp_path / "tiles.csv"
    table.write_text(
        "gfx,cu_num,model_dim,inter_dim,experts,topk,tokens,quant,world_size,"
        "gemm1_mnk,gemm2_mnk,split_local,return_chunk_tokens,intra_comm,fanout_ctas_per_dest\n"
        "gfx950,256,3584,3072,56,16,512,a8w4,16,96x256x256,32x256x256,0,64,sdma,9\n"
    )
    monkeypatch.setenv(cfg.TUNE_TABLE.env, str(table))
    monkeypatch.setattr(cfg, "_chip", lambda: ("gfx950", 256))
    tile, row = cfg.select_stage1_with_tune(
        token=512 * 16, model_dim=3584, inter_dim=3072, expert=58, topk=16, quant="a8w4"
    )
    # The nearest expert-count row must supply both stages, even on an unsplit
    # path where the transport request cannot be honored.
    plan = cfg.build_stage2_plan(
        row,
        stage1=tile,
        mtpr=512,
        topk=16,
        local_experts=58,
        world_size=16,
        gpus_per_node=8,
        buffered=False,
        allow_sdma=True,
    )
    assert tile["source"] == "table" and tile["gemm1_tile_m"] == 96
    assert (plan.bm, plan.bn, plan.bk, plan.chunk_tokens) == (32, 256, 256, 64)
    assert not plan.sdma


def test_missing_table_uses_rules_for_both_stages(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv(cfg.TUNE_TABLE.env, str(tmp_path / "missing.csv"))
    monkeypatch.setattr(cfg, "_chip", lambda: ("gfx950", 256))
    tile, row = cfg.select_stage1_with_tune(
        token=128 * 6, model_dim=5120, inter_dim=2304, expert=24, topk=6, quant="a8w4"
    )
    assert tile["source"] == "default" and row is None
    plan = cfg.build_stage2_plan(
        row,
        stage1=tile,
        mtpr=128,
        topk=6,
        local_experts=24,
        world_size=16,
        gpus_per_node=8,
        buffered=False,
        allow_sdma=True,
    )
    assert not plan.sdma and plan.chunk_tokens == 128 // cfg.NUM_QP
    assert (plan.bm, plan.bn, plan.bk) == (32, 128, 256)
