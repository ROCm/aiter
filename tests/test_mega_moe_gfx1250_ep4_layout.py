# SPDX-License-Identifier: MIT
"""DSV4.1 EP4 routing hint: test the shared receive bounds without a GPU."""

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl")
install_mori_stand_in()

from aiter import ActivationType, QuantType
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as MM
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk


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
