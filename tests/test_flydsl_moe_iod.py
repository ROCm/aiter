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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_auto_cache(monkeypatch):
    """The public API never destructively packs tensors owned by its caller."""
    import gc

    attempts = []

    def pack(weight, *, stage, tile_n, scale=None):
        attempts.append(stage)
        weight.add_(stage)
        if scale is not None:
            scale.add_(1)
        return iod.PlacedMoEWeight(
            weight,
            torch.zeros_like(weight),
            weight.data_ptr(),
            weight.shape,
            stage,
            "interleave",
            "fp4",
            tile_n,
            iod.RUNTIME_XCC,
        )

    monkeypatch.setattr(iod, "pack_moe_weight_", pack)
    w1, w2, scale = [torch.zeros(8, device="cuda") for _ in range(3)]
    key = tuple(map(id, (w1, w2, scale)))
    pair = iod._cached_kimi_pair(w1, w2, scale)
    assert all(not t.any() for t in (w1, w2, scale))
    with torch.cuda.stream(torch.cuda.Stream()):
        assert iod._cached_kimi_pair(w1, w2, scale) is pair
        assert pair[1].weight.eq(2).all()
    assert attempts == [1, 2]
    scale.add_(1)
    assert iod._cached_kimi_pair(w1, w2, scale)[2].eq(2).all()
    w2.fill_(3)
    assert iod._cached_kimi_pair(w1, w2, scale)[1].weight.eq(5).all()
    assert attempts == [1, 2] * 3
    assert key in iod._kimi_cache
    del w1
    gc.collect()
    assert key not in iod._kimi_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_auto_cache_declined_w2(monkeypatch):
    probes = []

    def pack(weight, *, stage, tile_n, scale=None):
        if stage == 2:
            probes.append(weight.data_ptr())
            return weight
        weight.fill_(1)
        scale.fill_(1)
        return iod.PlacedMoEWeight(
            weight,
            torch.zeros_like(weight),
            weight.data_ptr(),
            weight.shape,
            stage,
            "interleave",
            "fp4",
            tile_n,
            iod.RUNTIME_XCC,
        )

    monkeypatch.setattr(iod, "pack_moe_weight_", pack)
    w1, w2, scale = [torch.zeros(8, device="cuda") for _ in range(3)]
    assert iod._cached_kimi_pair(w1, w2, scale) is None
    assert len(probes) == 3 and len(set(probes)) == 1
    assert probes[0] % (2 * iod.RUN) == 0
    assert tuple(map(id, (w1, w2, scale))) not in iod._kimi_cache
    assert all(not t.any() for t in (w1, w2, scale))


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


@pytest.mark.parametrize("rows,experts", [(6144, 2), (768, 16)])
@pytest.mark.parametrize("panel_k", [4, 8, iod.K4_N2])
def test_panel_physical_phase_and_reader(rows, experts, panel_k):
    # Include a partial first page, a batch boundary and a TP expert boundary.
    phases = torch.arange(16) % 2
    parity = (torch.arange(128) >> 2) & 1
    first = 119
    plan = iod._plan(phases, first, 2, 1344, 28, parity, panel_k=panel_k)
    w = torch.randint(256, (experts, rows, 1792), dtype=torch.uint8)
    raw = w.view(2, 1344, iod.RUN)
    ref = w.clone()
    placed = iod._place(w, raw, plan, 0, 1, "interleave", "fp4", 128, panel_k=panel_k)
    group = torch.arange(96)[:, None]
    col = group // 2
    step = torch.arange(28)
    q = col // 8 * 224 + col % 8 + step * 8
    if panel_k == iod.K4_N2:
        # Each wave owns seven stripes, with four K steps per stripe.
        pair = (col // 2) * 56 + (step % 7) * 8 + (step // 7) * 2 + col % 2
    elif panel_k == 8:
        local = q % 224
        full = (local & ~63) | ((local & 7) << 3) | ((local >> 3) & 7)
        tail = 192 + ((local & 7) << 2) + ((local >> 3) & 3)
        pair = q - local + torch.where(local < 192, full, tail)
    else:
        pair = (q & ~27) | ((q & 3) << 3) | ((q >> 3) & 3)
    side = (placed.blocks[:, None] >> step) & 1
    addr = first + pair
    assert torch.equal(
        side ^ phases[addr // 128] ^ parity[addr % 128], (group % 2).expand_as(side)
    )
    restored = raw.view(-1, iod.RUN)[2 * pair + side]
    if panel_k == iod.K4_N2:
        restored = restored.view(-1, 7, 4, 2, 1024).permute(0, 3, 1, 2, 4)
    else:
        restored = restored.view(-1, 28, 8, 1024).transpose(1, 2)
    assert torch.equal(restored.reshape_as(ref), ref)


def test_panel_scale_physical_phase_and_reader():
    scale = torch.randint(256, (160, 14336), dtype=torch.uint8)
    phases = torch.tensor([1, 0, 1])
    parity = torch.arange(128) & 1
    packed, masks = iod._scale_plan(scale, phases, parity)
    group = torch.arange(160)[:, None]
    start = group // 2 * 14336
    logical = start + torch.arange(14336)
    pair = logical // iod.RUN
    side = (masks[:, None] >> (28 + pair - start // iod.RUN)) & 1
    addr = scale.data_ptr() % iod.PAGE // (2 * iod.RUN) + pair
    assert torch.equal(
        side ^ phases[addr // 128] ^ parity[addr % 128], (group % 2).expand_as(side)
    )
    assert torch.equal(packed[2 * pair + side, logical % iod.RUN], scale)


@pytest.mark.parametrize("panel_k", [0, 4, 8, iod.K4_N2])
def test_ep8_w2_panel_phase(panel_k):
    # One physical group is four experts x seven pairs x two 128-row halves.
    first = 91
    phases = torch.arange(32) % 2
    parity = (torch.arange(iod.PAIRS) >> 3) & 1
    plan = iod._plan(phases, first, 2, 2688, 48, parity, panel_k)
    groups = torch.arange(8 * 28)[:, None]
    step = torch.arange(24)
    col = (groups // 4) * 2 + groups % 2
    if panel_k == iod.K4_N2:
        pair = (col // 2) * 48 + (step // 4) * 8 + (col % 2) * 4 + step % 4
    elif panel_k:
        q = (col // 8) * 192 + col % 8 + step * 8
        mask = panel_k - 1
        pair = (q & ~(mask * 9)) | ((q & mask) << 3) | ((q >> 3) & mask)
    else:
        pair = col * 24 + step
    addr = first + pair
    side = (groups // 2 % 2) ^ phases[addr // 128] ^ parity[addr % 128]
    references = (pair * 2 + side).view(2, -1)
    assert torch.equal(plan + torch.arange(2)[:, None] * 2688, references)
    assert torch.equal(references.flatten().sort().values, torch.arange(5376))


@pytest.mark.parametrize("steps,cols", [(3, 16), (24, 96)])
def test_w2_scale_stripes(steps, cols):
    # Exercise the final partial page and TP8 cross-expert half-stripe.
    scale = torch.randint(256, (8 * 3584, cols), dtype=torch.uint8)
    phases = torch.arange(4) % 2
    parity = torch.arange(iod.PAIRS) % 2
    packed, masks = iod._scale_plan(scale, phases, parity, steps)
    group = torch.arange(8 * 28)[:, None]
    tile_pair = group // 4
    inner = (group % 2) * (cols // 2) + torch.arange(cols // 2)
    if steps == 3:
        inner += tile_pair % 2 * 16
        first = tile_pair // 2
    else:
        first = tile_pair * 3
    stripe = inner // 32
    side = (masks[:, None] >> (24 + stripe)) & 1
    absolute = scale.data_ptr() % iod.PAGE // (2 * iod.RUN) + first + stripe
    assert torch.equal(
        side ^ phases[absolute // 128] ^ parity[absolute % 128],
        (group // 2 % 2).expand_as(side),
    )
    idx = ((first + stripe) * 2 + side) * 32 + inner % 32
    assert torch.equal(packed.view(-1, 256)[idx].reshape_as(scale), scale)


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


def test_runtime_xcc_pairing():
    rotating = (torch.arange(8)[None, :] + torch.arange(8)[:, None]) % 8
    assert iod._schedule(rotating) is None
    assert iod._paired_xccs(rotating)
    # A permutation is insufficient if paired blocks would choose one tile.
    rotating[0, [1, 4]] = rotating[0, [4, 1]]
    assert not iod._paired_xccs(rotating)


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
@pytest.mark.parametrize("rotation", [5, iod.RUNTIME_XCC])
@pytest.mark.parametrize(
    "ep,panel,sc",
    [
        (False, None, False),
        (True, None, False),
        (False, 0, False),
        (False, 0, True),
        (True, 0, False),
        (True, 0, True),
        (True, 4, False),
        (True, 8, True),
        (True, iod.K4_N2, False),
        (True, iod.K4_N2, True),
    ],
)
def test_native_v2_down(monkeypatch, ep, panel, sc, rotation):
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
            rotation,
        ),
    )
    e, h, k = (112, 3584, 3072) if ep else (896, 3584, 384)
    w = torch.randint(256, (e, h, k // 2), device="cuda", dtype=torch.uint8)
    scale = torch.randint(
        120, 123, (e * h, 96 if ep else 16), device="cuda", dtype=torch.uint8
    )
    placed_scale = scale.clone() if sc else scale
    placed = moe_iod.pack_moe_weight_(
        w.clone(),
        stage=2,
        tile_n=256,
        panel_k=panel,
        scale=placed_scale if sc else None,
    )
    assert isinstance(placed, moe_iod.PlacedMoEWeight)
    if panel is None:
        assert placed.panel_k == (iod.K4_N2 if ep else 0)
    tiles = (
        [(32, 128, 128), (32, 128, 256), (64, 256, 256), (64, 256, 128)]
        if ep
        else [(16, 128, 128), (16, 256, 128), (32, 256, 128)]
    )
    for bm, bn, bk in tiles:
        m = 7 * bm
        inputs = dict(
            inter_sorted_quant=torch.randint(
                0, 120, (m, k), dtype=torch.uint8, device="cuda"
            ),
            inter_sorted_shuffled_scale=torch.full(
                (7 * max(32, bm), scale.size(1)), 120, dtype=torch.uint8, device="cuda"
            ),
            sorted_expert_ids=torch.tensor(
                [0, 3, 4, 10, e // 2, e - 2, e - 1], dtype=torch.int32, device="cuda"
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
            BK=bk,
            is_ep=ep,
            SBM=bm,
            use_nt=True,
            a_dtype="fp8",
        )

        def run(weight):
            out = torch.zeros((m, h), dtype=torch.bfloat16, device="cuda")
            mxfp4_moe_gemm2(
                w2_u8=weight,
                w2_scale_u8=scale if weight is w else placed_scale,
                out=out,
                **inputs,
            )
            return out

        ref = run(w)
        assert ref.isfinite().all() and ref.any()
        assert torch.equal(run(placed), ref)
        if sc:
            with pytest.raises(ValueError, match="W2 scale"):
                mxfp4_moe_gemm2(
                    w2_u8=placed, w2_scale_u8=scale, out=torch.zeros_like(ref), **inputs
                )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run(placed)
        graph.replay()
        assert torch.equal(result, ref)

        # Reuse the sorted expert rows, routing each pair into two separate
        # slots of the same token. No concurrent writes to a route slot.
        if rotation == iod.RUNTIME_XCC and not sc:
            idx = torch.arange(m, device="cuda", dtype=torch.int32)
            routes = dict(
                inputs,
                epilog="reduce",
                M_logical=m // 2,
                topk=2,
                sorted_token_ids=(idx >> 1) | ((idx & 1) << 24),
            )
            buf = torch.empty((m // 2, 2, h), device=w.device, dtype=ref.dtype)
            with pytest.raises(ValueError, match="route rows"):
                mxfp4_moe_gemm2(
                    w2_u8=placed, w2_scale_u8=scale, out=buf[:1], **routes
                )
            mxfp4_moe_gemm2(w2_u8=w, w2_scale_u8=scale, out=buf, **routes)
            expected = buf.clone()
            assert torch.equal(expected.view_as(ref), ref)
            mxfp4_moe_gemm2(w2_u8=placed, w2_scale_u8=scale, out=buf, **routes)
            reduced = torch.cuda.CUDAGraph()
            with torch.cuda.graph(reduced):
                mxfp4_moe_gemm2(w2_u8=placed, w2_scale_u8=scale, out=buf, **routes)
            for _ in range(2):
                buf.fill_(float("nan"))
                reduced.replay()
                assert torch.equal(buf.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="ROCm"
)
@pytest.mark.parametrize("force_map", [True, False])
@pytest.mark.parametrize("runtime", [False, True])
def test_gfx950(monkeypatch, force_map, runtime):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    from aiter.ops.flydsl import moe_iod
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1, flydsl_moe_stage2
    from op_tests.flydsl_tests.test_flydsl_moe import (
        _generate_a8w4_gui_data,
        _stage1_tile_k,
    )

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    monkeypatch.setenv("AITER_FLYDSL_IOD_RUNTIME_XCC", str(int(runtime)))
    if runtime:
        monkeypatch.setattr(
            moe_iod, "_replay_rotation", lambda _: pytest.fail("unexpected calibration")
        )
    if force_map:
        # Even if the real probe declines, exercise both non-identity kernels.
        def synthetic(raw):
            phases = torch.arange(raw.numel() // moe_iod.PAGE + 2) % 2
            parity = torch.arange(moe_iod.PAIRS) % 2
            rank = moe_iod.RUNTIME_XCC if runtime else 0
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
    assert all((w.rotation == moe_iod.RUNTIME_XCC) == runtime for w in weights)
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
@pytest.mark.parametrize("rotation", [3, iod.RUNTIME_XCC])
@pytest.mark.parametrize("tp", [False, True])
@pytest.mark.parametrize(
    "panel_k,strip", [(None, 0), (0, 0), (4, 4), (8, 0), (iod.K4_N2, 0)]
)
def test_native_panel_stage1(monkeypatch, tp, panel_k, strip, rotation):
    """Check both actual W13 readers without atomic W2 rounding noise."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("requires gfx950")
    from aiter import dtypes
    from aiter.fused_moe import moe_sorting
    from aiter.moev2.segments.mxmoe import _mxfp4_a4w4_stage1_fw
    from aiter.ops.flydsl import moe_iod
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1
    from aiter.ops.quant import mxfp4_moe_sort_fwd, per_1x32_f8_scale_f8_quant

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    monkeypatch.setattr(
        moe_iod,
        "_measure",
        lambda raw: (
            torch.arange(raw.numel() // moe_iod.PAGE + 2) % 2,
            torch.arange(moe_iod.PAIRS) % 2,
            rotation,
        ),
    )
    torch.manual_seed(573)
    m, h, top = 53, 3584, 2
    e, k, bm = (896, 384, 16) if tp else (112, 3072, 32)
    w = torch.randint(256, (e, 2 * k, h // 2), dtype=torch.uint8, device="cuda").view(
        dtypes.fp4x2
    )
    w2 = torch.empty((e, h, k // 2), dtype=torch.uint8, device="cuda").view(
        dtypes.fp4x2
    )
    w.is_shuffled = w.gate_up_interleave = w2.is_shuffled = True
    scale = torch.randint(120, 123, (e * 2 * k, 112), dtype=torch.uint8, device="cuda")
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") / 4
    # An odd number of active experts including the final one.
    ids = torch.tensor(
        [0, 1, 7, 8, 10, e - 2, e - 1], dtype=torch.int32, device="cuda"
    )[torch.arange(m * top, device="cuda").view(m, top) % 7]
    tids, _, ex, valid, _ = moe_sorting(
        ids, torch.ones_like(ids, dtype=torch.float32), e, h, torch.bfloat16, bm
    )
    live = ((tids[: int(valid[0])] & 0xFFFFFF) < m).nonzero().flatten()
    assert live.numel() == m * top
    a, sx = per_1x32_f8_scale_f8_quant(
        x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    sa = mxfp4_moe_sort_fwd(
        sx, sorted_ids=tids, num_valid_ids=valid, token_num=m, cols=h
    )

    def run(weight):
        if tp:
            y, _ = _mxfp4_a4w4_stage1_fw(
                x,
                weight,
                w2,
                tids,
                ex,
                valid,
                None,
                top,
                w1_scale=scale,
                interleave=True,
                situ_beta=4.0,
                situ_linear_beta=25.0,
                kernelName1="flydsl_mxmoe_g1_a8w4_16x128x256_f16in_hpf_nt_fp8out_situv2_xcd4",
            )
        else:
            y, _ = flydsl_moe_stage1(
                a,
                weight,
                sorted_token_ids=tids,
                sorted_expert_ids=ex,
                num_valid_ids=valid,
                topk=top,
                tile_m=bm,
                tile_n=128,
                tile_k=256,
                a_dtype="fp8",
                b_dtype="fp4",
                act="situv2",
                situ_beta=4.0,
                situ_linear_beta=25.0,
                w1_scale=scale,
                a1_scale=sa,
                gate_mode="interleave",
                use_async_copy=True,
                out_dtype="fp8",
                v2_output_layout=True,
            )
        return y.view(torch.uint8).view(-1, k)

    ref = run(w)[live]
    placed = moe_iod.pack_moe_weight_(
        w, stage=1, tile_n=128, panel_k=panel_k, scale=scale, m_strip=strip
    )
    assert isinstance(placed, moe_iod.PlacedMoEWeight)
    assert placed.panel_k == (iod.K4_N2 if panel_k is None else panel_k)
    assert ref.any() and torch.equal(run(placed)[live], ref)
    with pytest.raises(ValueError, match="scale"):
        placed.stage1_options(scale.clone())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = run(placed)
    graph.replay()
    assert torch.equal(replay[live], ref)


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
