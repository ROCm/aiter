# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 ``shared_in`` (V4.1-Flash and M3.1 FP8 shared experts) on gfx950: which calls compute it in a kernel
and which run it dense, the input contract and the AOT declarations -- no GPU needed.

The kernel outputs are checked on GPUs by
op_tests/test_mega_moe_v41_shared.py (the tiles against the dense launches, one GPU) and
op_tests/multigpu_tests/test_mega_moe_v2.py --suite routes --network v41_flash or m31.
"""

import contextlib
import csv
import os
import types

import pytest

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
pytest.importorskip("mori.shmem", reason="MegaMoE's runtime imports mori")

import torch

from aiter.aot.flydsl import aot_cache
from aiter.aot.flydsl.sources import AOT_CACHES, ENV_NOT_CODE
from aiter.ops.flydsl.kernels.moe.mega_moe.v2 import mega_moe_v2
from aiter.ops.flydsl.kernels.moe.mega_moe.v2 import v41_shared_expert as v41
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.mega_moe_config import (
    FUSED_TOKEN_BUCKETS,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    ROUTE_STAGED,
    nearest_token_bucket,
    select_fused_config,
)
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.mega_moe_large_m import LargeMRuntime
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.mega_moe_small_m import (
    _SH_SYNC_WORDS,
    DispatchSlot,
    SmallMRuntime,
)
from aiter.ops.flydsl.kernels.moe.mega_moe.v2.weights import SharedExpertInput

MODEL_DIM, INTER_DIM = 5120, 2304
CPU = torch.device("cpu")


def _shared(
    rows,
    *,
    dense=None,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    device=CPU,
    per_row=False
):
    def t(n):
        return torch.zeros(n, dtype=torch.uint8, device=device)

    block = 1 if per_row else 32
    return SharedExpertInput(
        x_fp8=t(rows * model_dim).view(rows, model_dim),
        x_scale=t(rows * model_dim // 32).view(rows, model_dim // 32),
        gate_up=t(2 * inter_dim * model_dim),
        gate_up_scale=t((2 * inter_dim // block) * (model_dim // 32)),
        down=t(model_dim * inter_dim),
        down_scale=t((model_dim // block) * (inter_dim // 32)),
        dense=dense or (lambda: torch.zeros(rows, model_dim, dtype=torch.bfloat16)),
        w_scale_1x32=per_row,
    )


@pytest.mark.parametrize(
    "layout, expected",
    [
        ((8, 48, 5120, 2304), True),  # EP8 V4.1-Flash
        ((4, 96, 5120, 2304), True),  # EP4
        ((2, 192, 5120, 2304), True),  # EP2
        ((8, 52, 5120, 2304), True),  # EP8, R=32 redundant experts
        ((4, 112, 5120, 2304), True),  # EP4, R=64
        ((2, 208, 5120, 2304), True),  # EP2, R=32
        ((8, 52, 7168, 3072), False),  # V4-Pro, R=32
        ((8, 16, 5120, 2304), False),  # EP8 DSpark draft MoE (128 experts)
        ((4, 32, 5120, 2304), False),  # EP4 draft
        ((8, 48, 7168, 3072), False),  # V4-Pro
        ((8, 32, 7168, 2048), False),  # R1 / V3
        ((8, 112, 3584, 3072), False),  # Kimi-K3
        ((16, 24, 5120, 2304), False),  # an EP width the fused kernels do not serve
    ],
)
def test_only_v41_flash_main_layouts(layout, expected):
    assert v41.v41_shared_in_layout(*layout) is expected


def test_env_switch(monkeypatch):
    monkeypatch.delenv(v41.V41_SHARED_ENV, raising=False)
    assert v41.v41_shared_enabled()
    monkeypatch.setenv(v41.V41_SHARED_ENV, "0")
    assert not v41.v41_shared_enabled()
    monkeypatch.setenv(v41.V41_SHARED_ENV, "1")
    assert v41.v41_shared_enabled()


def test_input_contract():
    shared = _shared(7)
    assert shared.fits(7, MODEL_DIM, INTER_DIM, CPU)
    assert shared.fits(7, MODEL_DIM, INTER_DIM)  # no device given: not checked
    assert not shared.fits(8, MODEL_DIM, INTER_DIM, CPU)  # x of another row count
    assert not shared.fits(0, MODEL_DIM, INTER_DIM, CPU)
    # A tensor on another device would hand the kernel a foreign pointer.
    assert not shared.fits(7, MODEL_DIM, INTER_DIM, torch.device("cuda", 0))
    assert not shared.weights_fit(MODEL_DIM, INTER_DIM, torch.device("meta"))
    strided = _shared(7)
    strided.down = torch.zeros(2 * MODEL_DIM * INTER_DIM, dtype=torch.uint8)[::2]
    assert not strided.weights_fit(MODEL_DIM, INTER_DIM, CPU)
    wide = _shared(7)
    wide.gate_up_scale = torch.zeros(
        (2 * INTER_DIM // 32) * (MODEL_DIM // 32), dtype=torch.float32
    )
    assert not wide.weights_fit(MODEL_DIM, INTER_DIM, CPU)
    calls = []
    shared = _shared(3, dense=lambda: calls.append(1) or "rows")
    assert not shared.used_dense
    assert shared.dense() == "rows" and shared.used_dense and calls == [1]


@pytest.mark.parametrize(
    "gate_up, down, expected",
    [
        (1, 1, 1),
        (2, 1, 2),
        (3, 1, 0),
        (4, 1, 4),
        (5, 1, 5),
        (8, 1, 0),
        (4, 4, 0),
        (0, 1, 0),
        (1, 2, 0),
        (1, 0, 0),
        (None, 1, 0),
        (1, None, 0),
    ],
)
def test_dense_split_follows_the_tuned_table(monkeypatch, gate_up, down, expected):
    def split(rows, n, k):
        return gate_up if (n, k) == (2 * INTER_DIM, MODEL_DIM) else down

    monkeypatch.setattr(v41, "dense_kernel_ksplit", split)
    assert v41.dense_gate_up_ksplit(48, MODEL_DIM, INTER_DIM) == expected
    assert v41.dense_gate_up_ksplit(0, MODEL_DIM, INTER_DIM) == 0


@pytest.mark.parametrize(
    "name, expected",
    [
        ("flydsl_bmm_mxfp8_mfma_t48x64x512_w1x4_nb4_sk2_bd2_xcd", 2),
        ("flydsl_bmm_mxfp8_mfma_t16x32x256_w1x1_nb8_sk1_bd3_nt_sps", 1),
        ("flydsl_bmm_mxfp8_mfma_t16x16x256_w1x1_nb6_sk4_nt_sps", 4),
        ("flydsl_mxpsh_96x128x256_F8_F8_B16_w0_x4_sk1_pf", 1),
        ("flydsl_mxpsh_16x32x512_F8_F8_B16_w0_x0_sk1_pf_nt", 1),
        # decsk (#9589): its splits' FP32 partials summed in split order.
        ("flydsl_mxfp8_decsk_t32x128x128_w1x4_sk4_bd2", 4),
        ("flydsl_mxfp8_decsk_t48x192x128_w1x4_sk5_bd2", 5),
        ("flydsl_mxfp8_decsk_t64x128x128_w1x4_sk2_bd2", 2),
        ("flydsl_mxfp8_8w_256x256x128_F8_F8_B16_4x4", 1),
        # The 8-wave kernel's K split of its tail columns (an FP32 workspace and a reduce): another order.
        ("flydsl_mxfp8_8w_256x256x128_F8_F8_B16_2x8_ns4", 0),
        ("flydsl_mxfp8_8w_256x256x128_F8_F8_B16_4x4_ks2", 0),  # not an 8-wave name
        ("flydsl_mxfp8_4w_256x256x128_F8_F8_B16_xcd1_nt", 1),
        ("flydsl_mxfp8_4w_256x256x128_F8_F8_B16_xcd0", 1),
        ("flydsl_mxfp8_4w_256x256x128_F8_F8_B16_xcd1_sk2", 0),  # not a 4-wave name
        (
            "flydsl_newfamily_t16x32x128_sk1",
            0,
        ),  # a family the tiles are not checked against
        ("some_kernel_without_a_split", 0),
        ("", 0),
    ],
)
def test_dense_split_names(monkeypatch, name, expected):
    import aiter.ops.gemm_op_a8w8 as gemm

    assert v41.kernel_name_ksplit(name) == expected
    monkeypatch.setattr(
        gemm, "get_mxscale_bpreshuffle_config", lambda *a: {"kernelName": name}
    )
    assert v41.dense_kernel_ksplit(64, 2 * INTER_DIM, MODEL_DIM) == expected
    monkeypatch.setattr(gemm, "get_mxscale_bpreshuffle_config", lambda *a: None)
    assert v41.dense_kernel_ksplit(64, 2 * INTER_DIM, MODEL_DIM) == 0


def _v41_tuned_rows():
    path = os.path.join(
        os.path.dirname(aot_cache.__file__),
        "..",
        "..",
        "configs",
        "model_configs",
        "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
    )
    with open(path, newline="") as f:
        return [
            row
            for row in csv.DictReader(f)
            if row["gfx"] == "gfx950" and row["w_scale_block"] == "32x32"
        ]


def test_v41_tuned_rows_are_ones_the_tiles_reproduce():
    """The small-input route computes the shared expert in its tiles for up to 512 rows a rank. A V4.1-Flash tuned
    row there names a kernel family op_tests/test_mega_moe_v41_shared.py checks (gate_up unsplit or a SHARED_KSPLITS
    split, down unsplit), or one the tiles do not reproduce (split 0), whose calls run dense. Each shape keeps at least one row
    the tiles reproduce, so that check still compares the tiles against a dense kernel.
    """
    rows = _v41_tuned_rows()
    shapes = {
        (2 * INTER_DIM, MODEL_DIM): v41.SHARED_KSPLITS,
        (MODEL_DIM, INTER_DIM): (1,),
    }
    seen = {shape: 0 for shape in shapes}
    for row in rows:
        shape = (int(row["N"]), int(row["K"]))
        if shape in shapes and int(row["M"]) <= 512:
            ksplit = v41.kernel_name_ksplit(row["kernelName"])
            assert ksplit == 0 or ksplit in shapes[shape], row
            seen[shape] += ksplit != 0
    assert all(seen.values()), seen


def test_tiles_fit_two_workgroups_a_cu():
    for rows in (1, 8, 127, 128, 512):
        bm, g1_cols, g2_cols = v41.v41_shared_tile(rows)
        assert bm == (64 if rows >= 128 else 32)
        n1, n2 = v41.v41_shared_units(MODEL_DIM, INTER_DIM, g1_cols, g2_cols)
        assert n1 * g1_cols == INTER_DIM and n2 * g2_cols == MODEL_DIM
        # The small-input kernel keeps two workgroups a CU: its pool stays within half of 160 KiB.
        assert (
            v41.v41_shared_lds_bytes(
                model_dim=MODEL_DIM, inter_dim=INTER_DIM, bm=bm, g1_cols=g1_cols
            )
            <= 64 << 10
        )
    # Both shared GEMMs need a counter and an epoch per 32-row tile.
    assert _SH_SYNC_WORDS >= 16 + 4 * 512 // 32
    assert DispatchSlot.SEND_CNT == DispatchSlot.SH_ACT_SCALE + 1
    assert max(DispatchSlot) == DispatchSlot.P2P_ARRIVED == DispatchSlot.SEND_CNT + 4


def test_preloaded_variants_cover_the_calls(monkeypatch):
    # No chip to read the dense tuned table for (as on a CPU-only host): every split of every tile.
    def no_chip(*args):
        raise RuntimeError("no gfx arch")

    monkeypatch.setattr(v41, "dense_gate_up_ksplit", no_chip)
    seen = set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= 512):
        variants = v41.v41_shared_variants(bucket, 512)
        for rows in range(1, 513):
            if nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS) == bucket:
                assert {
                    (split, v41.v41_shared_tile(rows)) for split in v41.SHARED_KSPLITS
                } <= set(variants)
        seen |= set(variants)
    assert seen == {
        (s, t) for s in v41.SHARED_KSPLITS for t in ((32, 64, 128), (64, 128, 256))
    }


def test_preloaded_variants_follow_the_tuned_table(monkeypatch):
    """With the dense tuned table readable, a bucket preloads the (split, tile) its rows take and nothing for rows
    that run dense."""
    table = {
        rows: (4 if rows <= 80 else 5 if rows <= 160 else 0) for rows in range(1, 513)
    }
    monkeypatch.setattr(v41, "dense_gate_up_ksplit", lambda rows, *a: table[rows])
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= 512):
        want = {
            (table[rows], v41.v41_shared_tile(rows))
            for rows in range(1, 513)
            if nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS) == bucket and table[rows]
        }
        assert set(v41.v41_shared_variants(bucket, 512)) == want, bucket


def _small_stub(layout_ok=True, mtpr=512, world=8, epr=48, *, oai=False):
    stub = SmallMRuntime.__new__(SmallMRuntime)
    stub._v41_shared, stub._shared_oai = layout_ok, oai
    stub.mtpr, stub.dev = mtpr, CPU
    stub.model_dim, stub.inter_dim = (6144, 3072) if oai else (MODEL_DIM, INTER_DIM)
    stub._configs = {
        b: select_fused_config(
            b,
            mtpr,
            world_size=world,
            experts_per_rank=epr,
            model_dim=stub.model_dim,
            inter_dim=stub.inter_dim,
            quant="a8w4",
        )
        for b in FUSED_TOKEN_BUCKETS
        if b <= mtpr
    }
    return stub


@pytest.mark.parametrize("world", (4, 8))
def test_m31_requires_per_row_scales(world):
    stub = _small_stub(world=world, epr=128 // world, oai=True)
    dims = {"model_dim": stub.model_dim, "inter_dim": stub.inter_dim}
    shared = _shared(8, **dims, per_row=True)
    assert stub.shared_in_ready(8, shared) == 1
    assert not stub.shared_in_ready(8, _shared(8, **dims))
    shared.down_scale = shared.down_scale[:-1]
    assert not stub.shared_in_ready(8, shared)


def test_small_route_takes_shared_in(monkeypatch):
    monkeypatch.setattr(
        "aiter.ops.flydsl.kernels.moe.mega_moe.v2.mega_moe_small_m.dense_gate_up_ksplit",
        lambda rows, *a: 2 if 33 <= rows <= 64 else 1,
    )
    stub = _small_stub()
    ready = SmallMRuntime.shared_in_ready
    for rows in (1, 3, 8, 40, 192, 512):
        tok_done = stub._configs[
            nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS)
        ].fused_stage1.tok_done
        expected = 0 if tok_done else (2 if 33 <= rows <= 64 else 1)
        assert ready(stub, rows, _shared(rows)) == expected, rows
    assert ready(stub, 8, _shared(7)) == 0  # x of another row count
    assert not ready(stub, 8, _shared(8, per_row=True))  # V4.1 needs 32x32 scales.
    assert ready(stub, 0, _shared(1)) == 0
    assert ready(stub, 513, _shared(513)) == 0
    assert ready(_small_stub(layout_ok=False), 8, _shared(8)) == 0
    # The switch is MegaMoEV2's (test_forward_shared_dispatch), not the runtime's.
    before = [ready(stub, rows, _shared(rows)) for rows in (8, 40, 192)]
    monkeypatch.setenv(v41.V41_SHARED_ENV, "0")
    assert [ready(stub, rows, _shared(rows)) for rows in (8, 40, 192)] == before


def test_large_route_takes_shared_in(monkeypatch):
    stub = types.SimpleNamespace(
        _v41_shared=True, mtpr=16384, model_dim=MODEL_DIM, inter_dim=INTER_DIM, dev=CPU
    )
    ready = LargeMRuntime.shared_in_ready
    assert ready(stub, 600, _shared(600))
    assert not ready(stub, 600, _shared(600, per_row=True))
    assert not ready(stub, 600, _shared(601))
    assert not ready(stub, 0, _shared(1))
    assert not ready(
        types.SimpleNamespace(**{**vars(stub), "_v41_shared": False}), 600, _shared(600)
    )
    monkeypatch.setenv(v41.V41_SHARED_ENV, "0")
    assert ready(stub, 600, _shared(600))


def test_large_route_shared_fused(monkeypatch):
    """FusedStage1Knobs.shared_fused: off in every tune (the dense launches + the combine add), and where a config
    turns it on the kernel computes the shared expert for the row counts whose dense split its tiles reproduce.
    """
    from aiter.ops.flydsl.kernels.moe.mega_moe.v2 import mega_moe_large_m as large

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
                assert bool(config.fused_stage1.shared_fused) == on, (
                    world,
                    quant,
                    mtpr,
                )
    monkeypatch.setattr(
        large, "dense_gate_up_ksplit", lambda rows, *a: {648: 1, 700: 2}.get(rows, 0)
    )

    def config(plan, waves=8):
        return types.SimpleNamespace(
            fused_stage1=types.SimpleNamespace(shared_fused=plan),
            stage1=types.SimpleNamespace(num_waves=waves),
        )

    off, on = config(()), config((64, 256, 512, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1))
    stub = types.SimpleNamespace(
        _sh_workspace=(None,) * 3, model_dim=MODEL_DIM, inter_dim=INTER_DIM
    )
    split = LargeMRuntime._shared_fused_split
    assert [split(stub, on, rows) for rows in (648, 700, 720)] == [1, 2, 0]
    assert split(stub, off, 648) == 0
    assert split(stub, config(on.fused_stage1.shared_fused, 4), 648) == 0
    assert split(types.SimpleNamespace(_sh_workspace=None), on, 648) == 0

    # shared_kernel_16ths: the kernel takes whole leading m-tiles, the dense launches the rest in the same K split.
    def part(k):
        return types.SimpleNamespace(
            fused_stage1=types.SimpleNamespace(
                shared_fused=on.fused_stage1.shared_fused, shared_kernel_16ths=k
            )
        )

    kernel_rows = LargeMRuntime._shared_kernel_rows
    monkeypatch.setattr(
        large, "dense_gate_up_ksplit", lambda rows, *a: 2 if rows == 8192 else 1
    )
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
        n1, n2 = v41.v41_shared_units(MODEL_DIM, INTER_DIM, g1_cols, g2_cols)
        assert n1 * g1_cols == INTER_DIM and n2 * g2_cols == MODEL_DIM
        assert (
            v41.v41_shared_lds_bytes(
                model_dim=MODEL_DIM,
                inter_dim=INTER_DIM,
                bm=bm,
                g1_cols=g1_cols,
                nw=8,
            )
            <= 64 << 10
        )
    assert (
        large._SH_HEAD1
        >= 16
        > max(
            large._SH_DONE,
            large._SH_ALL,
            large._SH_DONE1,
            large._SH_OPEN,
        )
    )
    assert large._SH_HEAD2 == large._SH_HEAD1 + 8 * 16
    assert large._SH_CNT == large._SH_HEAD2 + 8 * 16


class _Runtime:
    def __init__(self, ready):
        self.ready, self.calls = ready, []

    def shared_in_ready(self, rows, shared):
        return self.ready

    def forward(self, x, wts, ids, **kw):
        self.calls.append(kw)
        return "fused"


def _v2_stub(small_ready=1, large_ready=True):
    stub = types.SimpleNamespace(
        _small_m_runtimes=[_Runtime(small_ready)],
        _bundle_plan=types.SimpleNamespace(small_m_mtprs=(512,)),
        _large_m=_Runtime(large_ready),
        routed=[],
    )

    def forward_route(route, x, wts, ids, **kw):
        stub.routed.append(route)
        return torch.ones((4, 2), dtype=torch.bfloat16)

    stub._forward_route = forward_route
    return stub


@pytest.mark.parametrize(
    "route, small_ready, large_ready, slice_output, env, path",
    [
        ((ROUTE_SMALL_M, 512), 1, True, True, None, "small"),
        ((ROUTE_SMALL_M, 512), 1, True, True, "1", "small"),
        ((ROUTE_SMALL_M, 512), 1, True, True, "0", "dense"),
        ((ROUTE_SMALL_M, 512), 0, True, True, None, "dense"),
        ((ROUTE_LARGE_M, 16384), 1, True, True, None, "large"),
        ((ROUTE_LARGE_M, 16384), 1, True, True, "0", "dense"),
        ((ROUTE_LARGE_M, 16384), 1, False, True, None, "dense"),
        ((ROUTE_LARGE_M, 16384), 1, True, False, None, "dense"),
        ((ROUTE_STAGED, 16384), 1, True, True, None, "dense"),
    ],
)
def test_forward_shared_dispatch(
    monkeypatch, route, small_ready, large_ready, slice_output, env, path
):
    if env is None:
        monkeypatch.delenv(v41.V41_SHARED_ENV, raising=False)
    else:
        monkeypatch.setenv(v41.V41_SHARED_ENV, env)
    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda stream: None)
    monkeypatch.setattr(
        mega_moe_v2.torch.cuda, "stream", lambda s: contextlib.nullcontext()
    )
    stub = _v2_stub(small_ready, large_ready)
    x = torch.zeros((3, 2), dtype=torch.bfloat16)
    shared = _shared(3, dense=lambda: torch.full((3, 2), 2.0, dtype=torch.bfloat16))
    out = mega_moe_v2.MegaMoEV2._forward_shared(
        stub,
        route,
        x,
        None,
        None,
        shared,
        stream=None,
        slice_output=slice_output,
        mask_invalid_slots=None,
        max_tokens=3,
    )
    if path == "small":
        assert (
            out == "fused" and stub._small_m_runtimes[0].calls[0]["shared_in"] is shared
        )
        assert not shared.used_dense and not stub.routed
    elif path == "large":
        assert out == "fused" and stub._large_m.calls[0]["shared_in"] is shared
        assert not shared.used_dense and not stub.routed
    else:
        # routed + dense, added into the routed rows in place (rows past this rank's own untouched).
        assert shared.used_dense and stub.routed == [route]
        assert torch.equal(out[:3], torch.full((3, 2), 3.0, dtype=torch.bfloat16))
        assert torch.equal(out[3:], torch.ones((1, 2), dtype=torch.bfloat16))


def test_forward_shared_without_rows(monkeypatch):
    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda stream: None)
    monkeypatch.setattr(
        mega_moe_v2.torch.cuda, "stream", lambda s: contextlib.nullcontext()
    )
    stub = _v2_stub(0, False)
    shared = _shared(1, dense=lambda: pytest.fail("no rows: no dense launch"))
    out = mega_moe_v2.MegaMoEV2._forward_shared(
        stub,
        (ROUTE_STAGED, 512),
        torch.zeros((0, 2), dtype=torch.bfloat16),
        None,
        None,
        shared,
        stream=None,
        slice_output=True,
        mask_invalid_slots=None,
        max_tokens=0,
    )
    assert (
        torch.equal(out, torch.ones((4, 2), dtype=torch.bfloat16))
        and not shared.used_dense
    )


def test_aot_caches_declare_the_shared_expert():
    # The switch selects kernels and changes none: it must not key the stage1 entries (setting it would miss
    # every prebuilt one), and the AOT source check accepts its read as not code.
    assert v41.V41_SHARED_ENV in aot_cache._env_reads(v41.__file__)
    assert v41.V41_SHARED_ENV in ENV_NOT_CODE
    for name in ("mega_moe_small_m_stage1", "mega_moe_large_m_stage1"):
        assert (
            "kernels/moe/mega_moe/v2/v41_shared_expert.py"
            in AOT_CACHES[name]["sources"]
        )
        assert v41.V41_SHARED_ENV not in AOT_CACHES[name].get("env", ())
        assert not aot_cache._undeclared_env(
            [v41.__file__], AOT_CACHES[name].get("env", ())
        )
