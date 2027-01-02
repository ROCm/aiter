# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 ``shared_in`` (an MXFP8 shared expert computed in the kernels; SwiGLU-OAI with 1x32 scales on the small-input
route) on gfx950: its limits, the launches the
runtimes pick for it and the AOT declarations -- no GPU needed.

The kernels' numbers are checked on GPUs by op_tests/test_mega_moe_shared_expert.py (the tiles against the dense
launches and FP32, one GPU) and op_tests/multigpu_tests/test_mega_moe_v2.py --suite routes (its [SHARED_IN] check; --network m31 the SwiGLU-OAI one).
"""

import ast
import contextlib
import dataclasses
import fnmatch
import types
from pathlib import Path

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

import torch

from aiter.aot.flydsl import aot_cache
from aiter.aot.flydsl.sources import AOT_CACHES
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_large_m as large
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_small_m as small
from aiter.ops.flydsl.kernels.mega_moe import shared_expert, shared_ksplit_table
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    FUSED_INTER_DIM_ALIGN,
    FUSED_MAX_MODEL_DIM,
    FUSED_MODEL_DIM_ALIGN,
    FUSED_TOKEN_BUCKETS,
    LARGE_M_MTPRS,
    nearest_token_bucket,
    select_fused_config,
)
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
    DispatchSlot,
    SmallMRuntime,
)
from aiter.ops.flydsl.kernels.mega_moe.weights import (
    SharedExpertInput,
    block_major_shared_scales,
    shared_in_limit_violation,
)

MODEL_DIM, INTER_DIM = 5120, 2304
CPU = torch.device("cpu")


def _shared(rows, *, model_dim=MODEL_DIM, inter_dim=INTER_DIM, device=CPU, act="silu"):
    def t(n):
        return torch.zeros(n, dtype=torch.uint8, device=device)

    block = 1 if act == "swigluoai" else 32
    return SharedExpertInput(
        x_fp8=t(rows * model_dim).view(rows, model_dim),
        x_scale=t(rows * model_dim // 32).view(rows, model_dim // 32),
        gate_up=t(2 * inter_dim * model_dim),
        gate_up_scale=t((2 * inter_dim // block) * (model_dim // 32)),
        down=t(model_dim * inter_dim),
        down_scale=t((model_dim // block) * (inter_dim // 32)),
    )


def _weights(shared):
    return shared.gate_up, shared.gate_up_scale, shared.down, shared.down_scale


@pytest.mark.parametrize(
    "dims", [(5120, 2304), (7168, 3072), (7168, 2048), (3584, 3072), (4096, 1536)]
)
def test_every_layout_within_the_limits(dims):
    model_dim, inter_dim = dims
    shared = _shared(3, model_dim=model_dim, inter_dim=inter_dim)
    for weights in (None, _weights(shared)):
        assert (
            shared_in_limit_violation(
                model_dim=model_dim,
                inter_dim=inter_dim,
                act="silu",
                swiglu_limit=7.0,
                weights=weights,
                device=CPU,
            )
            is None
        )


def _broken(name):
    shared = _shared(3)
    if (
        name == "shared inter"
    ):  # a shared expert whose inter_dim is not the routed experts'
        shared = _shared(3, inter_dim=2 * INTER_DIM)
    elif name == "1x32 scales":
        shared.gate_up_scale = torch.zeros(
            2 * INTER_DIM * MODEL_DIM // 32, dtype=torch.uint8
        )
    elif name == "128x128 scales":
        shared.down_scale = torch.zeros(
            (MODEL_DIM // 128) * (INTER_DIM // 128), dtype=torch.uint8
        )
    elif name == "fp32 scales":
        shared.gate_up_scale = torch.zeros(
            (2 * INTER_DIM // 32) * (MODEL_DIM // 32), dtype=torch.float32
        )
    elif name == "strided":
        shared.down = torch.zeros(2 * MODEL_DIM * INTER_DIM, dtype=torch.uint8)[::2]
    elif name == "misaligned":
        shared.down = torch.zeros(MODEL_DIM * INTER_DIM + 1, dtype=torch.uint8)[1:]
    elif name == "not a tensor":
        shared.down = None
    return shared


@pytest.mark.parametrize(
    "name",
    [
        "shared inter",
        "1x32 scales",
        "128x128 scales",
        "fp32 scales",
        "strided",
        "misaligned",
        "not a tensor",
    ],
)
def test_weight_limits(name):
    shared = _broken(name)
    kw = {
        "model_dim": MODEL_DIM,
        "inter_dim": INTER_DIM,
        "act": "silu",
        "swiglu_limit": 7.0,
    }
    assert shared_in_limit_violation(**kw, weights=_weights(shared), device=CPU)
    assert shared.violation(3, **kw, device=CPU)


def test_input_contract():
    kw = {
        "model_dim": MODEL_DIM,
        "inter_dim": INTER_DIM,
        "act": "silu",
        "swiglu_limit": 7.0,
    }
    shared = _shared(7)
    assert shared.violation(7, **kw, device=CPU) is None
    assert shared.violation(7, **kw) is None  # no device given: not checked
    assert "x_fp8" in shared.violation(8, **kw, device=CPU)  # x of another row count
    assert shared.violation(0, **kw, device=CPU)
    assert _shared(0).violation(0, **kw, device=CPU) is None
    # A tensor on another device would hand the kernel a foreign pointer.
    assert "gate_up" in shared.violation(7, **kw, device=torch.device("meta"))
    assert "clamped SiLU-mul" in shared.violation(7, **{**kw, "swiglu_limit": 0.0})
    # GEMM2's ring takes at least 4 128-K steps of inter_dim.
    assert "inter_dim=256" in shared_in_limit_violation(**{**kw, "inter_dim": 256})
    for act, limit in (("silu", 0.0), ("swigluoai", 0.0), ("situv2", 7.0)):
        kw.update(act=act, swiglu_limit=limit)
        assert "clamped SiLU-mul" in shared_in_limit_violation(**kw), act


def test_swigluoai_limits():
    """The SwiGLU-OAI shared expert (MiniMax-M3.1): 1x32 weight scales, the small-input kernel with MXFP8 payload
    rows (or m31_full_a4w4) only; a route past that is named, never run another way."""
    kw = {"model_dim": 6144, "inter_dim": 3072, "act": "swigluoai", "swiglu_limit": 7.0}
    oai = _shared(8, model_dim=6144, inter_dim=3072, act="swigluoai")
    assert oai.violation(8, **kw, device=CPU) is None
    assert "large-input" in oai.violation(8, **kw, large_input=True, device=CPU)
    assert "MXFP8 payload rows" in shared_in_limit_violation(**kw, fp4_rows=True)
    # 32x32 scales are not the SwiGLU-OAI tiles' (nor 1x32 the SiLU ones').
    assert "1x32" in _shared(8, model_dim=6144, inter_dim=3072).violation(8, **kw)
    assert "32x32" in oai.violation(8, **{**kw, "act": "silu"})
    shared = _shared(8, model_dim=6144, inter_dim=3072, act="swigluoai")
    shared.down_scale = shared.down_scale[:-1]
    assert "down_scale" in shared.violation(8, **kw)


def test_block_major_shared_scales():
    """block_major_shared_scales: the 4 K-group bytes of row 16 b + r and 128-K step k at dword (b K / 128 + k) 16 + r."""
    n, kb = 32, 8
    scale = torch.arange(n * kb, dtype=torch.int32).to(torch.uint8).view(n, kb)
    out = block_major_shared_scales(scale).view(-1, 4)
    for row in range(n):
        for k in range(kb // 4):
            dword = ((row // 16) * (kb // 4) + k) * 16 + row % 16
            assert torch.equal(out[dword], scale[row, 4 * k : 4 * k + 4])


@pytest.mark.parametrize(
    "model_dim, splits",
    [(5120, (1, 2, 4, 5)), (7168, (1, 2, 4)), (1536, (1, 2)), (512, (1,))],
)
def test_ksplits_divide_the_k_steps(model_dim, splits):
    """The tiles run a K split whose slices are whole 128-K steps (V4-Pro's 56 take no 5), at least as many as
    GEMM1's ring has stages (1536's 12 take no 4: 3 a slice)."""
    assert shared_expert.shared_ksplits(model_dim) == splits


def _table(monkeypatch, *ranges):
    """MegaMoE's K split table holding ``ranges`` (first_row, last_row, split) of V4.1-Flash's layout at 256 CUs."""
    monkeypatch.setattr(
        shared_expert, "GATE_UP_KSPLITS", {(256, MODEL_DIM, INTER_DIM): ranges}
    )


def test_split_lookup(monkeypatch):
    _table(monkeypatch, (17, 80, 4), (81, 128, 5))
    split = shared_expert.shared_gate_up_ksplit
    rows = (16, 17, 80, 81, 128, 129, 32768)
    assert [split(r, MODEL_DIM, INTER_DIM, 256) for r in rows] == [1, 4, 4, 5, 5, 1, 1]
    # Another CU count or layout has no range: split 1.
    assert split(48, MODEL_DIM, INTER_DIM, 128) == 1
    assert split(48, 7168, 3072, 256) == 1


def test_table_holds_splits_the_tiles_run():
    """MegaMoE's K split table (op_tests/sync_mega_moe_shared_ksplits.py writes it from the dense tuned table): data
    alone, for layouts within the fused kernels' and the shared expert's limits, ascending disjoint row ranges of
    splits > 1 both routes' tiles run, two ranges that touch with different splits."""
    # Its docstring and one literal: it imports, reads and computes nothing.
    tree = ast.parse(Path(shared_ksplit_table.__file__).read_text())
    assert ast.get_docstring(tree) is not None and len(tree.body) == 2
    table = tree.body[1]
    assert isinstance(table, ast.Assign)
    assert [ast.unparse(target) for target in table.targets] == ["GATE_UP_KSPLITS"]
    assert ast.literal_eval(table.value) == shared_ksplit_table.GATE_UP_KSPLITS
    for key, ranges in shared_ksplit_table.GATE_UP_KSPLITS.items():
        num_cu, model_dim, inter_dim = key
        assert num_cu > 0 and ranges, key
        assert model_dim % FUSED_MODEL_DIM_ALIGN == 0, key
        assert model_dim <= FUSED_MAX_MODEL_DIM, key
        assert inter_dim % FUSED_INTER_DIM_ALIGN == 0, key
        assert shared_expert.shared_layout_violation(model_dim, inter_dim) is None, key
        splits = set(shared_expert.shared_ksplits(model_dim))
        splits &= set(
            shared_expert.shared_ksplits(model_dim, large.LARGE_SHARED_KSPLITS)
        )
        end, prev = 0, None
        for first, last, split in ranges:
            assert end < first <= last <= LARGE_M_MTPRS[-1], key
            assert split > 1 and split in splits, key
            assert first > end + 1 or split != prev, key
            end, prev = last, split


def test_tiles_fit_two_workgroups_a_cu():
    for rows in (1, 8, 127, 128, 512):
        bm, g1_cols, g2_cols = shared_expert.default_shared_tile(rows)
        assert bm == (64 if rows >= 128 else 32)
        n1, n2 = shared_expert.shared_units(MODEL_DIM, INTER_DIM, g1_cols, g2_cols)
        assert n1 * g1_cols == INTER_DIM and n2 * g2_cols == MODEL_DIM
        # The small-input kernel keeps two workgroups a CU: its pool stays within half of 160 KiB.
        assert (
            shared_expert.shared_lds_bytes(
                model_dim=MODEL_DIM, inter_dim=INTER_DIM, bm=bm, g1_cols=g1_cols
            )
            <= 64 << 10
        )
    # The sync words hold a GEMM1 count and a ready epoch, then (tok_done kernels) a GEMM2 count and a done epoch,
    # for each 32-row m-tile of the capacity (at least 512's).
    for mtpr, tiles in ((64, 16), (512, 16), (1024, 32), (2048, 64)):
        assert small._sh_ready(mtpr) == small._SH_CNT + tiles
        assert small._sh_g2_cnt(mtpr) == small._SH_CNT + 2 * tiles
        assert small._sh_g2_done(mtpr) == small._SH_CNT + 3 * tiles
        assert small._sh_sync_words(mtpr) == small._SH_CNT + 4 * tiles
    assert DispatchSlot.SEND_CNT == DispatchSlot.SH_ACT_SCALE + 1
    assert max(DispatchSlot) == DispatchSlot.P2P_ARRIVED == DispatchSlot.SEND_CNT + 4


def test_preloaded_variants_are_the_calls(monkeypatch):
    """A bucket preloads exactly the (split, tile) its rows take, a split boundary inside it too."""
    _table(monkeypatch, (17, 80, 4), (81, 128, 5))
    S, L = (32, 64, 128), (64, 128, 256)
    expected = {
        1: {(1, S)},
        4: {(1, S)},
        8: {(1, S)},
        16: {(1, S), (4, S)},
        32: {(4, S)},
        64: {(4, S), (5, S)},
        128: {(5, S), (5, L), (1, L)},
        256: {(1, L)},
        512: {(1, L)},
    }
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= 512):
        variants = shared_expert.shared_variants(bucket, 512, MODEL_DIM, INTER_DIM, 256)
        assert set(variants) == expected[bucket], bucket
        # Another CU count or layout has no range: split 1.
        for num_cu, dims in ((128, (MODEL_DIM, INTER_DIM)), (256, (7168, 3072))):
            variants = shared_expert.shared_variants(bucket, 512, *dims, num_cu)
            assert {split for split, _ in variants} == {1}, (bucket, num_cu, dims)


def _configs(mtpr, world, epr, model_dim=MODEL_DIM, inter_dim=INTER_DIM, topk=6):
    return {
        b: select_fused_config(
            b,
            mtpr,
            world_size=world,
            experts_per_rank=epr,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            quant="a8w4",
        )
        for b in FUSED_TOKEN_BUCKETS
        if b <= mtpr
    }


def _small_stub(world=8, epr=48, model_dim=MODEL_DIM, inter_dim=INTER_DIM, oai=False):
    stub = types.SimpleNamespace(
        world_size=world,
        epr=epr,
        model_dim=model_dim,
        inter_dim=inter_dim,
        _g1_num_cu=256,
        _shared_oai=oai,
        _a_dtype="fp8",
        _m31_full_a4w4=False,
    )
    for name in (
        "_shared_config",
        "_shared_ksplit",
        "_shared_limits",
        "shared_in_violation",
        "_shared_act_rows",
    ):
        setattr(stub, name, types.MethodType(getattr(SmallMRuntime, name), stub))
    stub._shared_tile_fits = types.MethodType(SmallMRuntime._shared_tile_fits, stub)
    stub._shared_tile = types.MethodType(SmallMRuntime._shared_tile, stub)
    return stub


@pytest.mark.parametrize(
    "layout",
    [
        (8, 48, 5120, 2304),
        (4, 96, 5120, 2304),
        (8, 48, 7168, 3072),
        (8, 16, 5120, 2304),
    ],
)
def test_small_route_shared_config(layout):
    """A shared_in launch takes its bucket's config with tok_done off (shared_add's reducers wait for every flag) and
    the tuned shared_tile where its LDS fits two CTAs a CU beside the plan tables; the preload builds those.
    """
    world, epr, model_dim, inter_dim = layout
    stub = _small_stub(world, epr, model_dim, inter_dim)
    for bucket, config in _configs(512, world, epr, model_dim, inter_dim).items():
        twin = stub._shared_config(config)
        assert not twin.gemm1_knobs.tok_done
        assert twin == (
            config
            if not config.gemm1_knobs.tok_done
            else dataclasses.replace(
                config,
                gemm1_knobs=dataclasses.replace(config.gemm1_knobs, tok_done=False),
            )
        )
        tile = tuple(config.gemm1_knobs.shared_tile)
        rows = min(bucket, 512)
        fits = bool(tile) and shared_expert.shared_lds_bytes(
            model_dim=model_dim,
            inter_dim=inter_dim,
            bm=tile[0],
            g1_cols=tile[1],
            ring=small._shared_ring(tile[0], False),
        ) + small._plan_lds_bytes(epr, world, config.gemm1_knobs.local_counts) <= (
            80 << 10
        )
        expected = (
            tile
            if fits and rows >= tile[0]
            else shared_expert.default_shared_tile(rows)
        )
        assert stub._shared_tile(config, rows) == expected
        if layout == (8, 48, 5120, 2304) and tile:
            assert fits, (bucket, tile)  # the V4.1-Flash tune's tiles keep running


class _Launches:
    def __init__(self):
        self.calls = []

    def __call__(self, config, run_tokens, x, ids, wts, stream, **kw):
        self.calls.append((config, run_tokens, kw))


def _inputs(rows, model_dim=MODEL_DIM, topk=6):
    return (
        torch.zeros((rows, model_dim), dtype=torch.bfloat16),
        torch.zeros((rows, topk), dtype=torch.float32),
        torch.zeros((rows, topk), dtype=torch.int32),
    )


def _small_runtime(configs):
    stub = _small_stub()
    stub.__dict__.update(
        _configs=configs,
        mtpr=512,
        topk=6,
        dev=CPU,
        act="silu",
        swiglu_limit=7.0,
        w2=None,
        w2_scale=None,
        _idle_inputs=_inputs(1),
        w2_dispatch_table=lambda *a: None,
        prepare_shared_in=lambda: None,
        _select_config=lambda rows: configs[
            nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS)
        ],
        _launch=_Launches(),
        comb_op=types.SimpleNamespace(
            combine_output=lambda mtpr: torch.zeros(
                (mtpr, MODEL_DIM), dtype=torch.bfloat16
            )
        ),
    )
    return stub


def test_small_route_takes_shared_in(monkeypatch):
    _table(monkeypatch, (33, 64, 2))
    configs = _configs(512, 8, 48)
    stub = _small_runtime(configs)
    for rows in (1, 3, 8, 40, 192, 512):
        out = SmallMRuntime.forward(
            stub, *_inputs(rows), stream="s", shared_in=_shared(rows)
        )
        config, run_tokens, kw = stub._launch.calls.pop()
        bucket_config = configs[nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS)]
        assert config == stub._shared_config(bucket_config) and run_tokens == rows
        assert kw["shared_ksplit"] == (2 if 33 <= rows <= 64 else 1)
        assert kw["shared_tile"] == stub._shared_tile(config, rows)
        assert out.shape[0] == rows
    # Another CU count has no range: split 1.
    stub._g1_num_cu = 128
    SmallMRuntime.forward(stub, *_inputs(40), stream="s", shared_in=_shared(40))
    assert stub._launch.calls.pop()[2]["shared_ksplit"] == 1
    # A rank without rows has no shared expert to add: the plain launch.
    SmallMRuntime.forward(stub, *_inputs(0), stream="s", shared_in=_shared(0))
    config, run_tokens, kw = stub._launch.calls.pop()
    assert run_tokens == 0 and not kw
    assert config == configs[nearest_token_bucket(1, FUSED_TOKEN_BUCKETS)]
    with pytest.raises(ValueError, match="x_fp8"):
        SmallMRuntime.forward(stub, *_inputs(8), stream="s", shared_in=_shared(7))
    stub.swiglu_limit = 0.0
    with pytest.raises(ValueError, match="clamped SiLU-mul"):
        SmallMRuntime.forward(stub, *_inputs(8), stream="s", shared_in=_shared(8))
    assert not stub._launch.calls


def test_large_route_shared_fused(monkeypatch):
    """Gemm1Knobs.shared_fused: the V4.1-Flash tunes' plans (off where the dense launches measured faster), the
    default plan (every row in the kernel) at every other layout, tuned or not."""
    for world, epr in ((8, 48), (4, 96), (2, 192)):
        for quant in ("a8w4", "a4w4"):
            for mtpr in (1024, 16384):
                config = select_fused_config(
                    mtpr,
                    mtpr,
                    world_size=world,
                    experts_per_rank=epr,
                    model_dim=MODEL_DIM,
                    inter_dim=INTER_DIM,
                    quant=quant,
                )
                on = (world, quant, mtpr) in (
                    (8, "a4w4", 1024),
                    (8, "a8w4", 1024),
                    (4, "a8w4", 16384),
                ) or (world, mtpr) == (2, 16384)
                assert bool(config.gemm1_knobs.shared_fused) == on, (world, quant, mtpr)
    for world, epr, model_dim, inter_dim in (
        (8, 48, 7168, 3072),  # V4-Pro (tuned)
        (8, 32, 7168, 2048),  # R1 / V3 (tuned)
        (8, 40, 5120, 2304),  # V4.1-Flash dims, an untuned expert count
        (8, 20, 4096, 1536),  # untuned
    ):
        for mtpr in (2048, 16384):
            config = select_fused_config(
                mtpr,
                mtpr,
                world_size=world,
                experts_per_rank=epr,
                model_dim=model_dim,
                inter_dim=inter_dim,
                quant="a8w4",
            )
            k1 = config.gemm1_knobs
            plan = k1.shared_fused
            assert plan[:3] == (64, 256, 512) and k1.shared_kernel_16ths == 16, plan
            n1, n2 = shared_expert.shared_units(model_dim, inter_dim, *plan[1:3])
            assert n1 * plan[1] == inter_dim and n2 * plan[2] == model_dim
            # Every claimant a CTA of the grid, none of them a sender or the counts' producer.
            assert plan[3] == plan[8] and plan[6] == config.gemm1.num_dispatch_cu - 1
            assert plan[3] + config.gemm1.num_dispatch_cu < 256 * config.gemm1.grid_mult
    _table(monkeypatch, (700, 700, 2), (720, 720, 4))

    def config(plan):
        return types.SimpleNamespace(
            gemm1_knobs=types.SimpleNamespace(shared_fused=plan)
        )

    off, on = config(()), config((64, 256, 512, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1))
    stub = types.SimpleNamespace(
        model_dim=MODEL_DIM, inter_dim=INTER_DIM, _g1_num_cu=256
    )
    split = LargeMRuntime._shared_fused_split
    assert [split(stub, on, rows) for rows in (648, 700, 720)] == [1, 2, 4]
    assert split(stub, off, 648) == 0
    # Another CU count has no range: split 1.
    other_cu = types.SimpleNamespace(**{**stub.__dict__, "_g1_num_cu": 128})
    assert split(other_cu, on, 700) == 1

    # shared_kernel_16ths: the kernel takes whole leading m-tiles, the dense launches the rest in the same K split.
    def part(k):
        return types.SimpleNamespace(
            gemm1_knobs=types.SimpleNamespace(
                shared_fused=on.gemm1_knobs.shared_fused, shared_kernel_16ths=k
            )
        )

    kernel_rows = LargeMRuntime._shared_kernel_rows
    _table(monkeypatch, (8192, 8192, 2))
    assert [kernel_rows(stub, part(k), 16384, 1) for k in (16, 6, 4, 8)] == [
        16384,
        6144,
        4096,
        16384,
    ]
    assert kernel_rows(stub, part(8), 16384, 2) == 8192
    assert kernel_rows(stub, part(6), 1000, 1) == 320
    assert kernel_rows(stub, part(1), 600, 1) == 600
    # A workgroup (8 waves) a unit, in the pool.
    for bm, g1_cols, g2_cols in ((64, 256, 512), (64, 128, 256), (32, 128, 256)):
        assert bm in large._SH_TILE_ROWS
        n1, n2 = shared_expert.shared_units(MODEL_DIM, INTER_DIM, g1_cols, g2_cols)
        assert n1 * g1_cols == INTER_DIM and n2 * g2_cols == MODEL_DIM
        assert (
            shared_expert.shared_lds_bytes(
                model_dim=MODEL_DIM, inter_dim=INTER_DIM, bm=bm, g1_cols=g1_cols, nw=8
            )
            <= 64 << 10
        )
    assert (
        large._SH_HEAD1
        >= 16
        > max(large._SH_DONE, large._SH_ALL, large._SH_DONE1, large._SH_OPEN)
    )
    assert large._SH_HEAD2 == large._SH_HEAD1 + 8 * 16
    assert large._SH_CNT == large._SH_HEAD2 + 8 * 16


@pytest.mark.parametrize(
    "plan, part, slice_output, kernel_rows",
    [
        ((64, 256, 512), 16, True, 600),  # the kernel computes every row
        ((64, 256, 512), 16, False, 600),  # into the capacity's rows
        ((64, 256, 512), 6, True, 192),  # the dense launches ahead of it the rest
        ((), 16, True, 0),  # a tune without a plan: the dense launches
    ],
)
def test_large_route_takes_shared_in(
    monkeypatch, plan, part, slice_output, kernel_rows
):
    monkeypatch.setattr(large, "torch_stream", lambda stream: None)
    monkeypatch.setattr(large.torch.cuda, "stream", lambda s: contextlib.nullcontext())
    _table(monkeypatch)  # no range: every call runs split 1
    config = types.SimpleNamespace(
        gemm1_knobs=types.SimpleNamespace(shared_fused=plan, shared_kernel_16ths=part)
    )
    stub = types.SimpleNamespace(
        mtpr=1024,
        topk=6,
        dev=CPU,
        act="silu",
        swiglu_limit=7.0,
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        _a_dtype="fp8",
        _g1_scale_dim=MODEL_DIM // 32,
        _g1_num_cu=256,
        launch_config=lambda max_tokens: config,
        prepare_shared_in=lambda: None,
        dense=[],
        fused=[],
    )
    for name in (
        "_run_joint",
        "_shared_fused_split",
        "_shared_kernel_rows",
        "_shared_limits",
    ):
        setattr(stub, name, types.MethodType(getattr(LargeMRuntime, name), stub))
    stub._shared_dense = lambda shared, rows, start, out: stub.dense.append(
        (rows, start, out.shape)
    )
    stub._run_fused = lambda *a, comb_out=None, shared=None, post_norm=None: (
        stub.fused.append((comb_out.shape, shared, post_norm))
    )
    s_in = _shared(600)
    out = LargeMRuntime.forward(
        stub, *_inputs(600), max_tokens=700, slice_output=slice_output, shared_in=s_in
    )
    assert out.shape == (600 if slice_output else 1024, MODEL_DIM)
    assert stub.dense == (
        [(600, kernel_rows, (600, MODEL_DIM))] if kernel_rows < 600 else []
    )
    assert stub.fused == [
        ((600, MODEL_DIM), (1, s_in, kernel_rows) if kernel_rows else None, None)
    ]
    with pytest.raises(ValueError, match="x_fp8"):
        LargeMRuntime.forward(
            stub, *_inputs(600), max_tokens=700, shared_in=_shared(599)
        )


@pytest.mark.parametrize("a_dtype", ("fp4", "fp8"))
@pytest.mark.parametrize("mtpr", (1024, 2048))
def test_large_route_quant_input(monkeypatch, a_dtype, mtpr):
    """Only an FP8 route can reuse shared_in. Empty ranks still join without a quant launch."""
    monkeypatch.setattr(large, "torch_stream", lambda stream: None)
    monkeypatch.setattr(large.torch.cuda, "stream", lambda s: contextlib.nullcontext())
    launches = []
    monkeypatch.setattr(
        large,
        "per_1x32_mx_quant",
        lambda x, quant_mode, out: launches.append(quant_mode),
    )
    cols = MODEL_DIM // 2 if a_dtype == "fp4" else MODEL_DIM
    config = select_fused_config(
        384,
        mtpr,
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        quant="a4w4" if a_dtype == "fp4" else "a8w4",
    )
    stub = types.SimpleNamespace(
        mtpr=mtpr,
        topk=6,
        dev=CPU,
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        act="silu",
        swiglu_limit=10.0,
        _a_dtype=a_dtype,
        _g1_scale_dim=MODEL_DIM // 32,
        _quant_x=torch.empty(
            (3, cols), dtype=torch.uint8 if a_dtype == "fp4" else torch.float8_e4m3fn
        ),
        _quant_scale=torch.empty((3, MODEL_DIM // 32), dtype=torch.uint8),
        launch_config=lambda _: config,
        prepare_shared_in=lambda: None,
        _run_joint=lambda x, scales, *args, shared=None, **kw: (x, scales, shared),
    )
    stub._shared_limits = types.MethodType(LargeMRuntime._shared_limits, stub)
    for rows, shared_in in ((3, _shared(3)), (3, None), (0, _shared(0))):
        launches.clear()
        x, weights, ids = _inputs(rows)
        inp, scales, shared = LargeMRuntime.forward(
            stub, x, weights, ids, max_tokens=384, shared_in=shared_in
        )
        assert shared is (shared_in if rows else None)
        if shared is not None and a_dtype == "fp8":
            assert inp.data_ptr() == shared.x_fp8.data_ptr()
            assert scales.data_ptr() == shared.x_scale.data_ptr()
            assert not launches
        else:
            assert scales.shape == (rows, MODEL_DIM // 32)
            if mtpr == 1024:
                assert inp is x and not launches
            else:
                assert inp.shape == (rows, cols)
                assert launches == ([a_dtype] if rows else [])


def test_shared_in_is_prepared_on_first_use(monkeypatch):
    """A runtime holds no shared_in workspace and preloads no shared_in kernel until prepare_shared_in(), which the
    first forward with shared_in calls; it then points every dispatch table at the workspace, in place.
    """
    monkeypatch.setattr(small.torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(small.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        small.torch.cuda, "current_stream", lambda: types.SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(small.fx, "Stream", lambda s: s)
    _table(monkeypatch, (17, 80, 4), (81, 128, 5))
    configs = _configs(512, 8, 48)
    stub = _small_runtime(configs)
    table = torch.zeros(small.DISPATCH_TABLE_SIZE, dtype=torch.int64)
    stub.__dict__.update(
        _shared_ready=False,
        _g1_dispatch_workspace={},
        _g1_disp_template=[0] * small.DISPATCH_TABLE_SIZE,
        _g1_disp_by_w2={"w2": table},
    )
    for name in ("prepare_shared_in", "preload_aot_bundle"):
        setattr(stub, name, types.MethodType(getattr(SmallMRuntime, name), stub))

    def preloaded():
        stub._launch.calls = []
        SmallMRuntime.preload_aot_bundle(stub)
        return {kw["shared_ksplit"] for *_, kw in stub._launch.calls}

    assert preloaded() == {0} and not stub._g1_dispatch_workspace
    SmallMRuntime.forward(stub, *_inputs(0), stream="s", shared_in=_shared(0))
    workspace = stub._g1_dispatch_workspace
    assert set(workspace) == {"sh_sync", "sh_act", "sh_act_scale"}
    assert workspace["sh_act"].numel() == 512 * INTER_DIM
    for slot in (DispatchSlot.SH_SYNC, DispatchSlot.SH_ACT, DispatchSlot.SH_ACT_SCALE):
        ptr = workspace[slot.name.lower()].data_ptr()
        assert stub._g1_disp_template[slot] == table[slot] == ptr
    assert preloaded() == {0, 1, 4, 5}
    stub.prepare_shared_in()
    assert stub._g1_dispatch_workspace is workspace
    # Large-input route: the workspace of its shared_fused kernels; none inside a graph capture.
    config = select_fused_config(
        16384,
        16384,
        world_size=4,
        experts_per_rank=96,
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        quant="a8w4",
    )
    assert config.gemm1_knobs.shared_fused
    stub = types.SimpleNamespace(
        mtpr=16384,
        model_dim=MODEL_DIM,
        inter_dim=INTER_DIM,
        act="silu",
        swiglu_limit=7.0,
        dev=CPU,
        _bucket_configs=(config,),
        _shared_ready=False,
        _sh_workspace=None,
    )
    for name in ("_shared_limits", "shared_in_violation"):
        setattr(stub, name, types.MethodType(getattr(LargeMRuntime, name), stub))
    LargeMRuntime.prepare_shared_in(stub)
    assert stub._shared_ready and stub._sh_workspace[1].numel() == 16384 * INTER_DIM
    monkeypatch.setattr(small.torch.cuda, "is_current_stream_capturing", lambda: True)
    stub = types.SimpleNamespace(**{**stub.__dict__, "_shared_ready": False})
    with pytest.raises(RuntimeError, match="graph capture"):
        LargeMRuntime.prepare_shared_in(stub)


def test_aot_caches_declare_the_shared_expert():
    # The shared expert and its K split table read no environment: they select no kernel the AOT keys do not name.
    files = [shared_expert.__file__, shared_ksplit_table.__file__]
    assert not any(aot_cache._env_reads(f) for f in files)
    for name in ("mega_moe_small_m", "mega_moe_large_m"):
        for source in ("shared_expert.py", "shared_ksplit_table.py"):
            assert f"kernels/mega_moe/{source}" in AOT_CACHES[name]["sources"]
        assert not aot_cache._undeclared_env(files, AOT_CACHES[name].get("env", ()))


def test_split_choice_reads_nothing_of_dense():
    """No MegaMoE kernel module, nor MegaMoE's AOT driver, imports or names the dense GEMMs' kernels, their kernel
    names or tuned tables, or the script that syncs MegaMoE's table with them -- in an import, a name or a string
    (an importlib import, a file or environment read): the split is the table's. (The dense launches the
    large-input route may run, gemm_a8w8_blockscale* and silu_and_mul, choose no split.)
    """
    modules = (
        "aiter.ops.flydsl.gemm_a8w8_mxfp8*",
        "aiter.ops.flydsl.mxscale_preshuffle_kernels",
        "op_tests*",
        "sync_mega_moe_shared_ksplits",
    )
    names = ("*mxscale_bpreshuffle*", "parse_*kernel_name", "AITER_CONFIGS")
    strings = (*modules, *names, "AITER_CONFIG*", "*tuned*.csv")
    files = {
        f"aiter.ops.flydsl.kernels.mega_moe.{path.stem}": path
        for path in Path(shared_expert.__file__).parent.glob("*.py")
    }
    driver = Path(aot_cache.__file__).with_name("mega_moe.py")
    files["aiter.aot.flydsl.mega_moe"] = driver
    found = []
    for module, path in sorted(files.items()):
        tree = ast.parse(path.read_text())
        # Docstrings are prose: they may name the sync script.
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and ast.get_docstring(node, clean=False) is not None
        }
        for node in ast.walk(tree):
            imported, named, text = [], [], []
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # Resolved as aot_cache._kernel_imports does.
                base = module.rsplit(".", node.level)[0] if node.level else ""
                target = ".".join(part for part in (base, node.module) if part)
                imported = [target, *(f"{target}.{alias.name}" for alias in node.names)]
                named = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute):
                named = [node.attr]
            elif isinstance(node, ast.Name):
                named = [node.id]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = [] if id(node) in docstrings else [node.value]
            checks = ((imported, modules), (named, names), (text, strings))
            for words, patterns in checks:
                found += [
                    (path.name, node.lineno, word)
                    for word in words
                    if any(fnmatch.fnmatchcase(word, p) for p in patterns)
                ]
    assert not found, found


def test_route_aware_preparation(monkeypatch):
    """An instance whose large-input route cannot compute shared_in (the SwiGLU-OAI shared expert of MiniMax-M3.1)
    prepares its small-input routes only and names the limit of a call the large-input route takes; an instance
    without a route that computes it refuses."""
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import instance_bundle_plan

    class _Route:
        def __init__(self, violation):
            self.violation, self.prepared = violation, False

        def shared_in_violation(self):
            return self.violation

        def prepare_shared_in(self):
            self.prepared = True

    monkeypatch.setattr(mega_moe_v2, "note_instance_state", lambda *a, **k: None)
    plan = instance_bundle_plan(
        16384,
        arch="gfx950",
        num_cu=256,
        world_size=8,
        model_dim=6144,
        inter_dim=3072,
        experts=128,
        topk=4,
        quant="a8w4",
        swiglu_limit=7.0,
        act="swigluoai",
    )
    assert plan.large_m and plan.small_m_mtprs
    mega = object.__new__(mega_moe_v2.MegaMoEV2)
    mega.mtpr, mega._bundle_plan = 16384, plan
    mega._small_m_runtimes = [_Route(None) for _ in plan.small_m_mtprs]
    mega._large_m = _Route("act='swigluoai': the large-input kernel")
    small_cap = plan.small_m_mtprs[-1]
    assert mega.shared_in_violation(small_cap) is None
    assert "large-input" in mega.shared_in_violation(16384)
    assert "large-input" in mega.shared_in_violation()
    mega.prepare_shared_in()
    assert (
        all(r.prepared for r in mega._small_m_runtimes) and not mega._large_m.prepared
    )
    for route in mega._small_m_runtimes:
        route.violation = "no"
    with pytest.raises(
        ValueError, match="shared_in: act=.swigluoai.: the large-input kernel"
    ):
        mega.prepare_shared_in()
