# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU checks for the two R1 choices at the compact dispatch and GEMM lookup."""

from unittest.mock import Mock

import pytest
import torch
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl")
install_mori_stand_in()

from aiter.ops import gemm_op_a4w4 as gemm
from aiter.ops.flydsl import a4w4_mxscale_bpreshuffle_gemm_gfx1250 as kernels
from aiter.ops.flydsl import r1_gfx1250 as r1
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import recipe
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import (
    base,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import (
    dispatch_compact as compact,
)


@pytest.fixture(autouse=True)
def gfx1250(monkeypatch):
    for module, arch in ((gemm, "get_gfx"), (r1, "get_gfx_runtime")):
        monkeypatch.setattr(module, arch, lambda: "gfx1250")
        monkeypatch.setattr(module, "get_cu_num", lambda: 256)
    for var in (
        "AITER_R1_NUMERICS",
        "AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE",
        "AITER_SELECT",
    ):
        monkeypatch.delenv(var, raising=False)
    gemm._a4w4_mxscale_config.cache_clear()
    yield
    gemm._a4w4_mxscale_config.cache_clear()


def _config(topk=9, wire="fp4", **options):
    return recipe.MegaMoEConfig(
        recipe.MegaMoERecipe(dispatch="compact", dispatch_wire=wire, **options),
        recipe.MegaMoEGeometry(
            rank=0,
            world_size=4,
            model_dim=7168,
            inter_dim=2048,
            experts=260,
            topk=topk,
            max_tokens_per_rank=8,
        ),
    )


@pytest.mark.parametrize("s1f", [False, True])
@pytest.mark.parametrize("mode", [None, "bf16_route", "dense_sk1"])
def test_compact_weight_pointer(monkeypatch, mode, s1f):
    """Stop at the ordinary dispatch launch or the deferred GEMM1 handoff."""
    if mode:
        monkeypatch.setenv("AITER_R1_NUMERICS", mode)
    config = _config()
    # Build the actual stage with CPU scratch. The arena is mapped only by
    # shape and the plan and device launches are intercepted.
    monkeypatch.setattr(compact, "_compact_gemm_align_m", lambda config: 64)

    def fake_view(ptr, shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    for module in (compact, base):
        monkeypatch.setattr(module, "_from_gpu_ptr", fake_view)
    res = Mock(total_recv=torch.empty(1), token_destination_map=torch.empty(1))
    res.arena.local_ptr.return_value = 0
    stage = compact._CompactDispatch(config)
    stage.fusion = Mock()
    stage._plan_for = Mock()
    stage._precompile_s1f_plans = Mock()
    stage._launch_plan = Mock()
    stage._stage_ptrs = ()
    stage._build_kernels = lambda: dict.fromkeys(stage.specs)
    stage.build(res)
    buffers = stage._weight_buffers
    assert (buffers is not None) == (mode == "bf16_route")
    stage.fusion.wants_fused_quant.return_value = False
    stage.fusion.quantize.return_value = (torch.empty(1), 0, None)

    class Captured(Exception):
        pass

    launch = Mock(side_effect=Captured)
    stage.fusion.stash = launch
    monkeypatch.setattr(compact, "_run_compiled", launch)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(compact.fx, "Stream", lambda stream: None)
    for m in (8, 3, 0):
        w = torch.linspace(0.01, 0.98, m * 9).view(m, 9)
        ids = torch.arange(m * 9, dtype=torch.int32).view(m, 9)
        saved = w.clone()
        with pytest.raises(Captured):
            hidden = torch.empty(m, 7168, dtype=torch.bfloat16)
            stage.dispatch(hidden, w, ids, begin_step=False, s1f=s1f)
        args, kwargs = launch.call_args
        ptr = kwargs["wts_ptr"] if s1f else args[4]
        assert torch.equal(w, saved)
        assert stage._launch_plan.call_args.args[0] is ids
        if buffers is None:
            assert ptr == w.data_ptr()
        else:
            out = buffers[1][:m]
            assert out.dtype == torch.float32 and out.is_contiguous()
            assert ptr == out.data_ptr()
            assert torch.equal(out, saved.bfloat16().float())
            assert not m or not torch.equal(out, saved)


def test_compact_scope(monkeypatch):
    monkeypatch.setenv("AITER_R1_NUMERICS", "bf16_route")
    assert r1.compact_weight_buffers(_config(topk=8), "cpu") is None
    assert r1.compact_weight_buffers(_config(wire="fp8"), "cpu") is None
    assert r1.compact_weight_buffers(_config(post_expert_norm=True), "cpu") is None
    assert (
        r1.compact_weight_buffers(_config(combine_wires=("bf16", "fp8")), "cpu") is None
    )
    monkeypatch.setattr(r1, "get_gfx_runtime", lambda: "gfx1250-strict")
    assert r1.compact_weight_buffers(_config(), "cpu") is None


# Actual M, original general kernel, expected retuned general kernel.
_DOWN = (7168, 18432)
_GATE = (36864, 7168)
_TILES = [
    (
        _DOWN,
        (1, 2, 4, 8),
        "16x128x512_mw1_nw4_nb3_sk4_cm1_cn4",
        "16x128x1024_mw1_nw4_nb4_sk1_cm1_cn1",
    ),
    (
        _DOWN,
        (16,),
        "16x128x512_mw1_nw4_nb4_sk4_cm1_cn4",
        "16x128x1024_mw1_nw4_nb4_sk1_cm1_cn1",
    ),
    (
        _DOWN,
        (32,),
        "32x128x512_mw1_nw4_nb4_sk4_cm1_cn4",
        "32x128x1024_mw1_nw4_nb3_sk1_cm1_cn1",
    ),
    (
        _DOWN,
        (48, 64),
        "64x128x512_mw1_nw4_nb4_sk4_cm1_cn2",
        "64x64x1024_mw2_nw2_nb4_sk1_cm1_cn1",
    ),
    (
        _GATE,
        (1, 2, 4, 8),
        "16x512x512_mw1_nw4_nb2_sk2_cm1_cn4",
        "16x128x512_mw1_nw4_nb3_sk1_cm1_cn1",
    ),
]


@pytest.mark.parametrize("nk,ms,original,retuned", _TILES)
def test_dense_tiles(monkeypatch, nk, ms, original, retuned):
    prefix = kernels.GENERAL_NAME_PREFIX + "_t"
    for m in ms:
        for mode in ("default", "bf16_route", "dense_sk1"):
            monkeypatch.setenv("AITER_R1_NUMERICS", mode)
            name = r1.dense_mlp_kernel(m, *nk, prefix + original)
            assert name == prefix + (retuned if mode == "dense_sk1" else original)
            assert kernels.a4w4_kernel_launchable(name, m, *nk)


def test_lookup(monkeypatch):
    """The 48 and 49 lookups find the same 64 row. Only 48 opts in."""
    monkeypatch.setenv("AITER_R1_NUMERICS", "dense_sk1")
    prefix = kernels.GENERAL_NAME_PREFIX + "_t"
    _, _, old, new = _TILES[3]
    row = ("flydsl", prefix + old)
    rows = {
        ("gfx1250", 256, 48, *_DOWN): ("flydsl", "invalid"),
        ("gfx1250", 256, 64, *_DOWN): row,
    }
    monkeypatch.setattr(gemm, "AITER_CONFIGS", Mock())
    monkeypatch.setattr(gemm, "_load_a4w4_mxscale_tuned", lambda _: rows)
    monkeypatch.setattr(gemm, "get_padded_m", lambda m, n, k, gl: 64 if gl else m)
    lookup = gemm._a4w4_mxscale_config
    assert lookup(48, *_DOWN) == ("flydsl", prefix + new)
    assert lookup(49, *_DOWN) == row
    assert lookup(48, *_DOWN, False) == row
    rows[("gfx1250", 256, 64, *_DOWN)] = ("asm", "asm")
    assert lookup(64, *_DOWN) == ("asm", "asm")
    rows.clear()
    _, _, old, new = _TILES[-1]
    monkeypatch.setattr(gemm, "flydsl_a4w4_fallback_kernel", lambda *args: prefix + old)
    assert lookup(1, *_GATE) == ("flydsl", prefix + new)
    monkeypatch.setattr(gemm, "_FLYDSL_AVAILABLE", False)
    assert lookup(2, *_GATE) is None


def test_preserve_selection(monkeypatch):
    monkeypatch.setenv("AITER_R1_NUMERICS", "dense_sk1")
    old = kernels.GENERAL_NAME_PREFIX + "_t" + _TILES[3][2]
    other = old.replace("_nb4", "_nb3")
    assert r1.dense_mlp_kernel(48, *_DOWN, other) == other
    assert r1.dense_mlp_kernel(48, 7168, 16384, old) == old
    for var, value in (
        ("AITER_SELECT", "power"),
        ("AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE", "custom.csv"),
    ):
        monkeypatch.setenv(var, value)
        assert r1.dense_mlp_kernel(48, *_DOWN, old) == old
        monkeypatch.delenv(var)
    monkeypatch.setattr(r1, "get_gfx_runtime", lambda: "gfx1250-strict")
    assert r1.dense_mlp_kernel(48, *_DOWN, old) == old
    monkeypatch.setattr(r1, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(r1, "get_cu_num", lambda: 240)
    assert r1.dense_mlp_kernel(48, *_DOWN, old) == old
    monkeypatch.setattr(r1, "get_cu_num", lambda: 256)
    monkeypatch.setattr(kernels, "a4w4_kernel_launchable", lambda *args: False)
    assert r1.dense_mlp_kernel(48, *_DOWN, old) == old


def test_choices_are_exclusive(monkeypatch):
    monkeypatch.setenv("AITER_R1_NUMERICS", "bf16_route,dense_sk1")
    with pytest.raises(ValueError, match="AITER_R1_NUMERICS"):
        r1.compact_weight_buffers(_config(), "cpu")
