# SPDX-License-Identifier: MIT
"""DSV4.1 EP4 routing hint: test the shared receive bounds without a GPU."""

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


def _config(cap, world=4):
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
        experts=384,
        topk=6,
        max_tokens_per_rank=cap,
    )
    return MM.MegaMoEConfig(recipe=recipe, geometry=geometry)


@pytest.mark.parametrize("cap", [256, 384, 512, 8192, 32768])
def test_skewed_ep4_boundaries(monkeypatch, cap):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.delenv("AITER_EP4_SKEWED", raising=False)
    cfg = _config(cap)
    assert mk.slots_tokens(cfg) == min(cap, 512)
    monkeypatch.setenv("AITER_EP4_SKEWED", "1")
    slots = mk.slots_variants(cfg)
    compact = mk.compact_variants(cfg)
    lo, hi, tile, ctas = compact[0]
    assert slots[-1][1] == lo == 4 * 255
    assert hi == 4 * min(cap, 512)
    assert (tile["tile_m"], tile["tile_k"], ctas) == (64, 256, 3)
    assert "ep4" not in tile
    assert mk.stream_reason(cfg, tile, ctas) is None
    if cap > 512:
        assert compact[1][0] == hi
        assert compact[1][2]["tile_m"] == 128
        assert compact[1][2]["ep4"] == "plain"
    assert compact[-1][1] == 4 * cap


@pytest.mark.parametrize(
    "cap,world,loc",
    [
        (128, 4, 0),
        (255, 4, 0),
        (513, 4, 0),
        (4096, 4, 0),
        (8191, 4, 0),
        (32768, 4, 1),
        (32768, 8, 0),
        (32768, 16, 0),
    ],
)
def test_other_layouts_unchanged(monkeypatch, cap, world, loc):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", str(loc))
    monkeypatch.delenv("AITER_EP4_SKEWED", raising=False)
    cfg = _config(cap, world)
    before = mk.slots_variants(cfg), mk.compact_variants(cfg)
    monkeypatch.setenv("AITER_EP4_SKEWED", "1")
    assert (mk.slots_variants(cfg), mk.compact_variants(cfg)) == before


def test_slots_share_compact_rows(monkeypatch):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.delenv("AITER_EP4_SKEWED", raising=False)
    cfg = _config(32768)
    assert mk.slots_row_regions(cfg) == mk.compact_row_regions()
    regions = mk.slots_regions(cfg)
    assert "slots_rows" not in regions and "slots_rowmap" not in regions
    assert regions["disp_out"] == 96 * mk.slots_cap(cfg) * mk.wire_row(cfg)
    # An instance without compact keeps its own rows.
    monkeypatch.setattr(mk, "compact_reason", lambda config: "off")
    assert mk.slots_row_regions(cfg) == ("slots_rows", "slots_rowmap")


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
