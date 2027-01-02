# SPDX-License-Identifier: MIT
"""DSV4.1 EP4 megakernel: shared buffers and next_norm checks without a GPU."""

from types import SimpleNamespace

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl")
install_mori_stand_in()

import numpy as np
import torch

from aiter import ActivationType, QuantType
from aiter.ops.flydsl import mega_iod_locality as iod
from aiter.ops.flydsl.iod_loc1 import granule_bit
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as MM
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host, kernel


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


@pytest.mark.parametrize("experts", [384, 400, 448])
def test_ep8_eplb_copies_keep_the_helper_protocol(monkeypatch, experts):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    cfg = _config(16384, world=8, experts=experts)
    out = mk.compact_variants(cfg)
    assert out[-1][1] == 8 * 16384  # placed weights have no staged fallback
    helper = [v for v in out if "ep4" in v[2]]
    assert helper == out[-len(helper) :] and len(helper) == (2 if experts == 384 else 1)
    assert all(v[2]["ep4"] == "plain" for v in helper)
    assert helper[0][0] == 8 * (896 if experts == 384 else 1280)


def test_ep8_copies_the_placement_refuses_keep_the_generic_path(monkeypatch):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    assert mk._dsv_stream(_config(16384, world=8, experts=416))
    cfg = _config(16384, world=8, experts=400)  # 50 a rank
    assert not mk._dsv_stream(cfg)
    assert all("ep4" not in v[2] for v in mk.compact_variants(cfg))


@pytest.mark.parametrize("experts", [400, 416, 448])
def test_ep16_eplb_experts_follow_384(monkeypatch, experts):
    """The 384-expert kernels, whatever the copies, but never its helper."""
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    for cap in (2048, 16384):
        base, cfg = (_config(cap, world=16, experts=e) for e in (384, experts))
        assert mk.slots_variants(cfg) == mk.slots_variants(base)
        assert mk.compact_variants(cfg) == mk.compact_variants(base)
        monkeypatch.setenv("AITER_EP16_EPLB", "1")
        assert ("ep4" in mk.compact_variants(base)[-1][2]) == (cap == 16384)
        assert all("ep4" not in v[2] for v in mk.compact_variants(cfg))
        monkeypatch.delenv("AITER_EP16_EPLB")
    # A placement needs a multiple of four experts a rank.
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    assert mk._dsv_stream(_config(16384, world=16, experts=experts)) == (experts == 448)


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("experts", [384, 448])
def test_ep16_compact_runs_64_producers(monkeypatch, placed, experts):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    if placed:
        monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    out = mk.compact_variants(_config(16384, world=16, experts=experts))
    assert out and all(tile["producers"] == 64 for _, _, tile, _ in out)


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize(
    "world,experts,steps",
    [
        (8, 384, [(48, 16), (128, 32), (384, 64), (448, 64)]),
        (8, 448, [(64, 16), (192, 32), (384, 64), (512, 64)]),
        (16, 384, None),
        (16, 400, None),
        (16, 448, None),
    ],
)
def test_ep8_ep16_slots_steps(monkeypatch, placed, world, experts, steps):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    if placed:
        monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    steps = steps or [(96 if placed else 128, 32), (256, 64)]
    out = mk.slots_variants(_config(16384, world=world, experts=experts))
    assert [(hi // world, tile["tile_m"]) for _, hi, tile in out] == steps
    for _, hi, tile in out:
        # Weights stream to 384 tokens a rank whatever the copies.
        assert ("weight_th" in tile) == (hi <= 384 * world)
        assert ("ep4" in tile) == (world == 8 and experts == 384 and hi == 48 * 8)


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("experts", [384, 448])
def test_rolled_drain_follows_the_ep8_helper(monkeypatch, placed, world, experts):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    if placed:
        monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    out = mk.compact_variants(_config(16384, world=world, experts=experts))
    assert world != 8 or any("ep4" in tile for _, _, tile, _ in out)
    for _, _, tile, _ in out:
        want = world in mk.ROLLED_DRAIN_WORLDS and "ep4" in tile
        assert bool(tile.get("rolled_drain")) == want


@pytest.mark.parametrize("placed", [False, True])
def test_late_g2_claim(monkeypatch, placed):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    if placed:
        monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    for world in (4, 8, 16):
        cfg = _config(16384, world=world)
        for _, hi, tile in mk.slots_variants(cfg):
            assert bool(tile.get("late_g2")) == (world != 8 or hi <= 384 * 8)
        out = mk.compact_variants(cfg)
        late = [(lo // world, hi // world) for lo, hi, t, _ in out if t.get("late_g2")]
        assert late == {4: [], 8: [(896, 1280)], 16: [(256, 512)]}[world]
        # The cut leaves no step without a kernel.
        assert [v[0] for v in out[1:]] == [v[1] for v in out[:-1]]
    # EPLB copies start the EP8 helper past the steps that gain.
    copies = mk.compact_variants(_config(16384, world=8, experts=448))
    assert not any(v[2].get("late_g2") for v in copies)
    cfg = _config(16384, world=4, experts=376)
    assert not any(v[2].get("late_g2") for v in mk.slots_variants(cfg))


@pytest.mark.parametrize(
    "world,experts,tile_m,flag",
    [
        (4, 384, 32, "RUN_RESERVE"),
        (4, 384, 64, "BATCH_RESERVE"),
        (4, 448, 64, "BATCH_RESERVE"),
        (8, 384, 32, "BATCH_RESERVE"),
        (8, 448, 64, "BATCH_RESERVE"),
        (2, 384, 64, None),
        (16, 384, 64, "BATCH_RESERVE"),
        (16, 400, 64, "BATCH_RESERVE"),
    ],
)
def test_shared_experts_keep_the_slot_reservations(
    monkeypatch, world, experts, tile_m, flag
):
    """Only EP2, not measured, drops them; nobody takes the 24-expert decode."""

    class Built(Exception):
        pass

    def stop(**static):
        raise Built(static)

    monkeypatch.setattr(kernel, "KCtx", stop)
    for shared in ((), (1, 2304)):
        with pytest.raises(Built) as built:
            kernel.make_megakernel(
                rank=0,
                npes=world,
                experts=experts,
                experts_per_rank=experts // world,
                topk=6,
                model_dim=5120,
                inter_dim=2304,
                max_tok_per_rank=2048,
                cap=2048,
                row_stride=2880,
                off_disp=0,
                off_rowmap=0,
                off_ctl=0,
                off_comb_inp=0,
                comb_slot_stride=10240,
                arena_handle=0,
                stage1_act=1,
                workers=512,
                tile_m=tile_m,
                tile_n=256,
                tile_k=256 if tile_m == 32 else 128,
                num_buffers=3,
                tile_n2=256,
                tile_k2=256 if tile_m == 32 else 128,
                num_buffers2=3,
                shared_experts=shared,
            )
        static = built.value.args[0]
        on = {k for k in ("RUN_RESERVE", "BATCH_RESERVE") if static[k]}
        if shared:
            assert on == ({flag} if flag else set())
            assert not static["SLOT_DECODE"]
        else:
            assert on == {flag or "BATCH_RESERVE"}


@pytest.mark.parametrize(
    "experts,world", [(376, 4), (456, 4), (392, 8), (464, 8), (464, 16)]
)
def test_other_expert_counts_keep_the_generic_protocol(monkeypatch, experts, world):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    cfg = _config(32768, world=world, experts=experts)
    assert all("ep4" not in v[2] for v in mk.compact_variants(cfg))


@pytest.mark.parametrize("experts", [384, 400, 448])
def test_placed_slots_end_where_compact_wins(monkeypatch, experts):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    cfg = _config(32768, experts=experts)
    assert mk.slots_tokens(cfg) == 704
    last = mk.slots_variants(cfg)[-1][2]
    assert last["tile_m"] == 64 and last["weight_th"] == (1, 1)
    assert (last["tile_n2"], last["tile_k2"]) == (512, 128)
    lo, _, tile, _ = mk.compact_variants(cfg)[0]
    assert lo == 4 * 704 and tile["tile_m"] == 128 and tile["ep4"] == "iod"


@pytest.mark.parametrize("experts", [48, 50, 56, 96, 98, 100, 112])
@pytest.mark.parametrize("nt,kt", [(9, 40), (10, 18)])
def test_predecoded_rows_address_every_granule(experts, nt, kt):
    """The rows' short masks and 16-bit origins give the stock table's address."""
    assert experts in iod._EP4_ROWS_EXPERTS
    d, lu = iod._units(experts, nt, 2)
    pages = np.random.default_rng(experts).integers(0, 2, 4096)
    stages = lu * kt

    def bits(first):
        return iod._run_bits(d[:, None], first, 64, pages, 2)

    masks = [bits(2 * stages), bits(stages >> 3), bits(2 * stages + 64)]
    table = np.stack([*masks, np.zeros_like(masks[0])], 1).view(np.int32)
    out = iod._ep4_phase_rows(table, lu, nt, kt)
    assert np.array_equal(out[: len(lu)], table)
    rows = out[len(lu) :].view(np.uint32).reshape(2, len(lu), 4)[0]
    for j in range(2 * kt):
        got = rows[:, (j >> 1) & 1] >> (j >> 2) & 1
        assert np.array_equal(got, granule_bit(d, 2 * stages + j, pages, 2))
    for m in range(kt):
        got = rows[:, 2] >> (m >> 1) & 1
        assert np.array_equal(got, granule_bit(d, (stages + m) >> 3, pages, 2))
    assert np.array_equal(rows[:, 3] & 0xFFFF, 2 * stages)
    assert np.array_equal(rows[:, 3] >> 16, stages)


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
