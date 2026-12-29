# SPDX-License-Identifier: MIT
"""DSV4.1 EP4 megakernel: shared buffers and next_norm checks without a GPU."""

from types import SimpleNamespace

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl")
install_mori_stand_in()

import torch

from aiter import ActivationType, QuantType
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as MM
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host


def _config(cap, world=4, experts=384):
    recipe = MM.MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Silu,
        gate_mode=MM.GateMode.INTERLEAVE.value,
        quant_type=QuantType.per_1x32,
        swiglu_limit=0.0,
    )
    geometry = MM.MegaMoEGeometry(
        rank=0,
        world_size=world,
        model_dim=5120,
        inter_dim=2304,
        experts=experts,
        topk=6,
        max_tokens_per_rank=cap,
    )
    return MM.MegaMoEConfig(recipe=recipe, geometry=geometry)


def test_slots_share_compact_rows(monkeypatch):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    cfg = _config(32768)
    assert mk.slots_row_regions(cfg) == mk.compact_row_regions()
    regions = mk.slots_regions(cfg)
    assert "slots_rows" not in regions and "slots_rowmap" not in regions
    assert regions["disp_out"] == 96 * mk.slots_cap(cfg) * mk.wire_row(cfg)
    # An instance without compact keeps its own rows.
    monkeypatch.setattr(mk, "compact_reason", lambda config: "off")
    assert mk.slots_row_regions(cfg) == ("slots_rows", "slots_rowmap")


@pytest.mark.parametrize("experts", [384, 400, 448])
def test_eplb_copies_keep_the_ep4_protocol(monkeypatch, experts):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    cfg = _config(32768, experts=experts)
    lo, hi, tile, _ = mk.compact_variants(cfg)[-1]
    assert lo < 4 * 8192 and hi == 4 * 32768  # no staged fallback
    assert tile["tile_m"] == 128 and tile["ep4"] == "plain"


@pytest.mark.parametrize("experts,world", [(376, 4), (456, 4), (448, 8)])
def test_other_expert_counts_keep_the_generic_protocol(monkeypatch, experts, world):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    cfg = _config(32768, world=world, experts=experts)
    assert all("ep4" not in v[2] for v in mk.compact_variants(cfg))


def test_scratch_keeps_the_largest_buffer():
    res = SimpleNamespace()
    small, large = (host._Scratch(res, "cpu") for _ in range(2))
    small.reserve("a2", 64)
    large.reserve("a2", 256)
    small.reserve("a2", 64)
    assert small.ptr("a2") == large.ptr("a2")
    assert small.buffers["a2"].numel() == 256
    other = host._Scratch(SimpleNamespace(), "cpu")
    assert not other.buffers


def test_next_norm_arguments():
    x = torch.zeros(4, 1024, dtype=torch.bfloat16)
    residual, x_out, xn_out = (torch.zeros_like(x) for _ in range(3))
    weight = torch.ones(1024, dtype=torch.bfloat16)
    mega = object.__new__(MM.MegaMoEGfx1250)
    mega._check_next_norm(x, (residual, weight, 1e-6, x_out, xn_out))
    mega._check_next_norm(x, (residual, weight, 1e-6, residual, xn_out))
    for bad in (
        (residual, weight, 1e-6, x_out, x_out),
        (residual, weight, 1e-6, x_out, residual),
        (residual.float(), weight, 1e-6, x_out, xn_out),
        (residual, weight[:512], 1e-6, x_out, xn_out),
        (residual[:2], weight, 1e-6, x_out, xn_out),
    ):
        with pytest.raises(ValueError, match="next_norm"):
            mega._check_next_norm(x, bad)
