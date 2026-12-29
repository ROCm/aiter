# SPDX-License-Identifier: MIT
"""CPU placement invariants and gfx950 two-stage integration tests."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import torch

# Keep CPU checks independent of ROCm and aiter's package initialization.
spec = importlib.util.spec_from_file_location(
    "moe_iod", Path(__file__).resolve().parents[1] / "aiter/ops/flydsl/moe_iod.py"
)
iod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iod)


@pytest.mark.parametrize(
    "rows,cols,tile",
    [
        (6144, 1792, 256),
        (3584, 1536, 256),
        (768, 1792, 128),
        (3584, 192, 128),
        (3584, 192, 256),
        (1024, 1792, 128),
        (3584, 256, 128),
    ],
)
def test_kimi_placement(rows, cols, tile):
    experts, first = 3, 31
    count = rows * cols // iod.RUN
    tile_runs = tile * cols // iod.RUN
    phases = torch.arange(32) % 2
    q = torch.arange(iod.PAIRS)
    parity = ((q >> 2) ^ (q >> 5)) & 1
    plan = iod._plan(phases, first, experts, count, tile_runs, parity)
    for e, perm in enumerate(plan):
        assert torch.equal(perm.sort().values, torch.arange(count))
        absolute = first + e * (count // 2) + perm // 2
        page = absolute // iod.PAIRS
        assert torch.equal(
            (perm % 2) ^ phases[page] ^ parity[absolute % iod.PAIRS],
            torch.arange(count) // tile_runs % 2,
        )
    w = torch.randint(256, (experts, rows, cols), dtype=torch.uint8)
    ref = w.clone()
    raw = w.view(experts, count, -1)
    stage, mode = (2, "") if rows == 3584 else (1, "interleave")
    rank = iod._schedule(torch.arange(8)[None, :])
    placed = iod._place(w, raw, plan, rank, stage, mode, "fp4", tile)
    assert placed.address == w.data_ptr()
    assert placed.rotation == rank
    steps = cols // 64
    group = torch.arange(rows // 128)[:, None]
    step = torch.arange(steps)
    g = tile // 128
    pair = (group // (2 * g) * g + group % g) * steps + step
    masks = placed.blocks.view(experts, -1, 1)
    blocks = (pair * 2 + ((masks >> step) & 1)).reshape(experts, count)
    assert torch.equal(blocks, plan)
    for e in range(experts):
        reordered = raw[e][blocks[e]]
        if stage == 1 and tile == 128:
            restored = reordered.view(-1, steps // 4, 4, 2, 1024).permute(0, 3, 1, 2, 4)
        else:
            restored = reordered.view(-1, steps, 8, 1024).transpose(1, 2)
        assert torch.equal(restored.reshape_as(ref[e]), ref[e])
    placed.unpack_args(stage, mode, "fp8", "fp4", None, w.device, 2 * cols, tile)
    with pytest.raises(ValueError):
        placed.unpack_args(
            stage, mode, "fp8", "fp4", None, w.device, 2 * cols, 384 - tile
        )
    with pytest.raises(ValueError):
        placed.unpack_args(
            3 - stage, mode, "fp8", "fp4", None, w.device, 2 * cols, tile
        )
    w.set_(w.clone())
    with pytest.raises(ValueError):
        placed.unpack_args(stage, mode, "fp8", "fp4", None, w.device, 2 * cols, tile)


@pytest.mark.parametrize("mask", [0, 1, 36, 73, 127])
def test_phase_with_rotating_launches(mask):
    offsets = torch.tensor(iod._OFFSETS).repeat(5, 1)
    offsets[0] = torch.arange(16) + 37
    phases = torch.tensor([1, 1, 0, 1, 0])
    xcc = (torch.arange(8) + torch.arange(6)[:, None]) % 8
    parity = torch.tensor([bin(q & mask).count("1") % 2 for q in range(iod.PAIRS)])
    homes = phases[:, None] ^ parity[offsets]
    fast = homes[None, :, :, None] ^ (xcc[:, None, None, :] // 4)
    times = 100 + 80 * (fast.unsqueeze(3) != torch.arange(2)[:, None])
    times[0, 2, 0, :, 3] = 900  # isolated noisy sample
    inferred, pattern = iod._phase(times, xcc, offsets)
    assert torch.equal(phases, inferred)
    assert torch.equal(parity, pattern)
    assert iod._schedule(xcc) is None
    assert iod._phase(times, xcc * 0, offsets) is None
    assert iod._phase(times * 0, xcc, offsets) is None
    times[3:, 1] = times[3:, 1].flip(2)
    assert iod._phase(times, xcc, offsets) is None


@pytest.mark.parametrize("gn", [6, 8, 14, 28, 48])
def test_calibrated_permutation(gn):
    for rotation in range(8):
        mapping = (torch.arange(8) + rotation) % 8
        assert iod._schedule(mapping.repeat(3, 1)) == rotation
        grid = torch.arange(gn * 7)
        base = grid // 8 * 8
        side = (grid + rotation) % 8 // 4
        tile = torch.where(base + 7 < len(grid), base + grid % 4 * 2 + side, grid)
        assert torch.equal(tile.sort().values, grid)
        full = base + 7 < len(grid)
        assert torch.equal(tile[full] % gn % 2, side[full])
        # MXMOE stripes whole pairs over four pairs of XCDs.
        pairs = grid % 4 * (len(grid) // 8) + grid // 8
        striped = torch.where(full, pairs * 2 + side, grid)
        assert torch.equal(striped.sort().values, grid)
        assert torch.equal(striped[full] % gn % 2, side[full])


def test_disabled(monkeypatch):
    monkeypatch.delenv("AITER_FLYDSL_IOD_PLACE", raising=False)
    w = object()
    assert iod.pack_moe_weight_(w, stage=1, tile_n=256) is w


@pytest.mark.parametrize("gn", [6, 14, 28])
def test_native_tp8_schedule(gn):
    for blocks in range(1, 33):
        grid = torch.arange(gn * blocks)
        complete = len(grid) // 8
        pair = grid % 4 * complete + grid // 8
        if gn == 6:
            start = pair // 6 * 6
            alt = start + pair % 2 * 3 + (pair % 6) // 2
            pair = torch.where(start + 6 <= complete * 4, alt, pair)
        width = 2 if gn == 28 else 1
        for rotation in range(8):
            side = ((grid + rotation) // 4) % 2
            tile = pair // width * (2 * width) + side * width + pair % width
            full = grid < 8 * complete
            tile = torch.where(full, tile, grid)
            assert torch.equal(tile.sort().values, grid)
            assert torch.equal(tile[full] % gn // width % 2, side[full])


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm"
)
def test_native_tp8_v2_short_k(monkeypatch):
    """No atomic ordering noise: one route per token, both readers, same W2."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    from aiter.ops.flydsl import moe_iod
    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    monkeypatch.setattr(
        moe_iod,
        "_measure",
        lambda raw: (
            torch.arange(raw.numel() // moe_iod.PAGE + 2) % 2,
            torch.arange(moe_iod.PAIRS) % 2,
            5,
        ),
    )
    e, h, k = 896, 3584, 384
    w = torch.randint(256, (e, h, k // 2), device="cuda", dtype=torch.uint8)
    scale = torch.randint(120, 123, (e * h, 16), device="cuda", dtype=torch.uint8)
    placed = moe_iod.pack_moe_weight_(w.clone(), stage=2, tile_n=256)
    assert isinstance(placed, moe_iod.PlacedMoEWeight)
    for bm, bn in [(16, 128), (16, 256), (32, 256)]:
        m = 7 * bm
        inputs = dict(
            inter_sorted_quant=torch.randint(
                0, 120, (m, k), dtype=torch.uint8, device="cuda"
            ),
            inter_sorted_shuffled_scale=torch.full(
                (7 * 32, 16), 120, dtype=torch.uint8, device="cuda"
            ),
            w2_scale_u8=scale,
            sorted_expert_ids=torch.tensor(
                [0, 3, 10, 92, 447, 887, 895], dtype=torch.int32, device="cuda"
            ),
            cumsum_tensor=torch.tensor([m, m], dtype=torch.int32, device="cuda"),
            sorted_token_ids=torch.arange(m, dtype=torch.int32, device="cuda"),
            sorted_weights=torch.ones(m, device="cuda"),
            M_logical=m,
            max_sorted=m,
            NE=e,
            D_HIDDEN=h,
            D_INTER=k,
            topk=1,
            BM=bm,
            BN=bn,
            BK=128,
            SBM=bm,
            use_nt=True,
            a_dtype="fp8",
        )

        def run(weight):
            out = torch.zeros((m, h), dtype=torch.bfloat16, device="cuda")
            mxfp4_moe_gemm2(w2_u8=weight, out=out, **inputs)
            return out

        ref = run(w)
        assert ref.isfinite().all() and ref.any()
        assert torch.equal(run(placed), ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run(placed)
        graph.replay()
        assert torch.equal(result, ref)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm"
)
@pytest.mark.parametrize("force_map", [True, False])
def test_gfx950(monkeypatch, force_map):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    from aiter.ops.flydsl import moe_iod
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2
    from op_tests.flydsl_tests.test_flydsl_moe import (
        _generate_a8w4_gui_data,
        _stage1_tile_k,
    )

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    if force_map:
        # Even if the real probe declines, exercise both non-identity kernels.
        def synthetic(raw):
            phases = torch.arange(raw.numel() // moe_iod.PAGE + 2) % 2
            parity = torch.arange(moe_iod.PAIRS) % 2
            rank = moe_iod._schedule(torch.arange(8)[None, :])
            return phases, parity, rank

        monkeypatch.setattr(moe_iod, "_measure", synthetic)
    m, hidden, inter, experts, topk = 7, 2048, 1024, 32, 2
    d = _generate_a8w4_gui_data(m, hidden, inter, experts, topk, 32)
    common = dict(
        sorted_token_ids=d["sorted_ids"],
        sorted_expert_ids=d["sorted_expert_ids"],
        num_valid_ids=d["num_valid_ids"],
        topk=topk,
        tile_m=32,
        tile_n=128,
        a_dtype="fp8",
        b_dtype="fp4",
        out_dtype="bf16",
    )

    def run(weights):
        out = torch.full(
            (m, topk, inter), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        flydsl_moe_stage1(
            a=d["a_q"],
            w1=weights[0],
            out=out,
            act="swiglu",
            gate_mode="interleave",
            tile_k=_stage1_tile_k(hidden),
            w1_scale=d["w1_scale_shuf"],
            a1_scale=d["a_scale_sort"],
            **common,
        )
        down = flydsl_moe_stage2(
            inter_states=d["a2_q"],
            w2=weights[1],
            tile_k=256,
            mode="atomic",
            w2_scale=d["w2_scale_shuf"],
            a2_scale=d["a2_scale_sort"],
            sorted_weights=d["sorted_weights"],
            **common,
        )
        return out, down

    # The generator's torch reference uses the *unquantized* intermediate.
    # Compare to plain FlyDSL with the exact same quantized input instead.
    plain = [d["w1_shuf"], d["w2_shuf"]]
    reference = run(plain)
    weights = [
        moe_iod.pack_moe_weight_(w, stage=s, tile_n=128) for s, w in enumerate(plain, 1)
    ]
    if not force_map and not all(
        isinstance(w, moe_iod.PlacedMoEWeight) for w in weights
    ):
        pytest.skip("real phase probe declined")
    assert all(isinstance(w, moe_iod.PlacedMoEWeight) for w in weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = run(weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run(weights)
        graph.replay()
    stream.synchronize()
    for pair in (eager, captured):
        for expected, value in zip(reference, pair):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm"
)
def test_mxmoe_iod_pad(monkeypatch):
    """The BN128 IOD tile must keep all six real tiles and zero both pad tiles."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    from aiter.moev2.segments.mxmoe import _mxfp4_a4w4_stage1_fw
    from aiter.ops.flydsl import moe_iod
    from op_tests.flydsl_tests.test_flydsl_moe import _generate_a8w4_gui_data

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    monkeypatch.setattr(
        moe_iod,
        "_measure",
        lambda raw: (
            torch.arange(raw.numel() // moe_iod.PAGE + 2) % 2,
            torch.zeros(moe_iod.PAIRS, dtype=torch.long),
            3,
        ),
    )
    m, h, k, e, top = 17, 2048, 512, 16, 2
    d = _generate_a8w4_gui_data(m, h, k, e, top, 16)
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") / 4

    def run(w):
        y, _ = _mxfp4_a4w4_stage1_fw(
            x,
            w,
            d["w2_shuf"],
            d["sorted_ids"],
            d["sorted_expert_ids"],
            d["num_valid_ids"],
            None,
            top,
            w1_scale=d["w1_scale_shuf"],
            interleave=True,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            kernelName1="flydsl_mxmoe_g1_a8w4_16x128x256_f16in_hpf_nt_fp8out_situv2_xcd4",
        )
        return y.view(torch.uint8)

    w = d["w1_shuf"]
    w.view(torch.uint8)[:, 768:].zero_()
    ref = run(w)
    placed = moe_iod.pack_moe_weight_(w, stage=1, tile_n=128)
    actual = run(replace(placed, intermediate_pad=128))
    slots = d["sorted_ids"][: int(d["num_valid_ids"][0])]
    live = ((slots & 0xFFFFFF) < m).nonzero().flatten()
    assert torch.equal(actual[live, :384], ref[live, :384])
    assert not actual[:, 384:].any()
