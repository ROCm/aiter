# SPDX-License-Identifier: MIT

"""Config, layout and gfx1151 correctness coverage for dense MXFP4 GEMM."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl")

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.flydsl import (
    PreparedMXFP4Weight,
    flydsl_gemm_mxfp4_w4a16,
    prepare_gemm_mxfp4_w4a16_weight,
)
from aiter.ops.flydsl.gemm_mxfp4_w4a16 import RUNTIME_M, _split_nibble_words, launch_mxfp4_w4a16
from aiter.ops.flydsl.gemm_mxfp4_w4a16_config import (
    B_LDS_MODES,
    MXFP4W4A16Config,
    _heuristic_config,
    _read_transfer_ranges,
    _read_tuned_configs,
    _transfer_config,
    _tuned_fields,
    _valid_tuned_fields,
    select_mxfp4_w4a16_config,
    validate_config,
)
from aiter.ops.flydsl.gemm_mxfp4_w4a16_policy import (
    general_mxfp4_w4a16_candidates,
)

_GFX1151 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or get_gfx_runtime_for_device() != "gfx1151",
    reason="Requires gfx1151",
)

_TUNED_M = {2**power for power in range(14)}
_QWEN_PROJECTIONS = (
    (34816, 5120),
    (5120, 17408),
    (16384, 5120),
    (96, 5120),
    (14336, 5120),
    (5120, 6144),
)


def test_narrow_shortlist_retains_vector_partial_stages():
    shape = (8, 117, 4992)
    candidates = general_mxfp4_w4a16_candidates(shape, 40, limit=8)
    vector = [cfg for cfg in candidates if cfg.vector_m_partials]
    assert {cfg.stage_k for cfg in vector} == {64, 128}
    for cfg in vector:
        validate_config(cfg, shape, general_schedules=True)



@pytest.mark.parametrize("n,k", _QWEN_PROJECTIONS)
def test_select_qwen_config(n, k):
    rows = _read_tuned_configs("gfx1151", n, k)
    assert _TUNED_M <= rows.keys()
    if (n, k) in ((34816, 5120), (5120, 17408)):
        assert {16, 64, 256, 513, 768, 1024, 2048} <= rows.keys()
    if (n, k) == (34816, 5120):
        assert {2, 4, 4096, 8192} <= rows.keys()
    for m, config in rows.items():
        assert select_mxfp4_w4a16_config("gfx1151", m, n, k, 40) is config
        assert select_mxfp4_w4a16_config("gfx1151", m, n, k, 32) is not config

    ends, anchors = _read_transfer_ranges("gfx1151")[n, k]
    assert ends[-1] == 8191
    assert all(start < end for start, end in zip(ends, ends[1:]))
    for start, end, anchor in zip((1, *ends), ends, anchors):
        assert anchor == 0 or anchor in rows
        for m in (start + 1, end):
            if m in rows or m > end:
                continue
            shape = (m, n, k)
            selected = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
            expected = (
                _transfer_config(rows[anchor], shape)
                if anchor else _heuristic_config(*shape, 40)
            )
            assert selected == expected
            assert select_mxfp4_w4a16_config("gfx1151", *shape, 32) == _heuristic_config(*shape, 32)


def test_tuned_rows_round_trip_without_unused_options():
    for n, k in _QWEN_PROJECTIONS:
        for config in _read_tuned_configs("gfx1151", n, k).values():
            values = _tuned_fields(config)
            assert _valid_tuned_fields(values)
            assert MXFP4W4A16Config(**values) == config
            assert not _valid_tuned_fields({**values, "obsolete_option": True})
            assert not _valid_tuned_fields({**values, "stage_k": False})
            assert not _valid_tuned_fields({k: v for k, v in values.items() if k != "stage_k"})


def test_exact_decoders_do_not_leak_to_transferred_rows():
    for n, k in _QWEN_PROJECTIONS:
        for m, config in _read_tuned_configs("gfx1151", n, k).items():
            if config.b_decode_interleave or config.b_decode_scale_reuse:
                transferred = _transfer_config(config, (m + 1, n, k))
                if transferred is not None:
                    assert not transferred.b_decode_interleave
                    assert not transferred.b_decode_scale_reuse


def test_unknown_projection_uses_heuristic():
    shape = (83, 3072, 2048)
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40) == _heuristic_config(*shape, 40)


@pytest.mark.parametrize(
    "shape,tile_n,stage_k,groups_n,split",
    [((13, 7680, 6016), 32, 32, 4, 2), ((64, 34816, 5120), 64, 16, 1, 1)],
)
def test_shared_scale_table_requires_unrolling(shape, tile_n, stage_k, groups_n, split):
    config = MXFP4W4A16Config(
        group_tile_n=tile_n, stage_k=stage_k, waves_per_group_n=1, wave_groups_n=groups_n,
        split_k=split, k_unroll=2, shared_b_scale_table=True,
    )
    validate_config(config, shape, general_schedules=True)
    with pytest.raises(ValueError, match="shared B scale table"):
        validate_config(replace(config, k_unroll=1), shape, general_schedules=True)


def test_prepare_odd_n():
    packed = torch.arange(15, dtype=torch.uint8).view(3, 5)
    scales = torch.tensor([[1], [2], [3]], dtype=torch.uint8)
    prepared = prepare_gemm_mxfp4_w4a16_weight(packed, scales)
    packed.zero_()
    scales.zero_()
    assert (prepared.n, prepared.k) == (3, 10)
    assert prepared.packed.tolist() == [
        [[0, 1, 2, 3], [5, 6, 7, 8], [10, 11, 12, 13]],
        [[4, 0, 0, 0], [9, 0, 0, 0], [14, 0, 0, 0]],
    ]
    assert prepared.scales.tolist() == [[1, 2, 3]]


def test_prepare_split_nibbles():
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76] * 4], dtype=torch.uint8)
    prepared = prepare_gemm_mxfp4_w4a16_weight(
        packed, torch.tensor([[127]], dtype=torch.uint8)
    )
    assert prepared.split_nibbles
    assert prepared.packed.tolist() == [[[0x40, 0x51, 0x62, 0x73]]] * 4


def _inputs(m, n, k):
    generator = torch.Generator().manual_seed(m + n + k)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator)
    scales = torch.randint(
        123, 127, (n, (k + 31) // 32), dtype=torch.uint8, generator=generator
    )
    a = (torch.randn((m, k), generator=generator) * k**-0.5).bfloat16()
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).view(n, k)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    weights = levels[(codes & 7).long()]
    weights = torch.where(codes & 8 != 0, -weights, weights)
    weights *= (scales.float() - 127).exp2().repeat_interleave(32, dim=1)[:, :k]
    reference = (a.float() @ weights.T).bfloat16().cuda()
    return (
        a.cuda(),
        prepare_gemm_mxfp4_w4a16_weight(packed.cuda(), scales.cuda()),
        reference,
    )


@_GFX1151
@pytest.mark.parametrize(
    "m,n,k", [(1, 96, 5120), (3, 33, 38), (29, 127, 250), (5, 1, 2)]
)
def test_dense_gemm(m, n, k):
    a, prepared, reference = _inputs(m, n, k)
    buffer = torch.full((m * n + 16,), -99.0, dtype=a.dtype, device=a.device)
    out = buffer[:-16].view(m, n)
    assert flydsl_gemm_mxfp4_w4a16(a, prepared, out=out) is out
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
    prepared.packed.bitwise_xor_(0x88)
    assert flydsl_gemm_mxfp4_w4a16(a, prepared, out=out) is out
    torch.testing.assert_close(out, -reference, rtol=0.016, atol=0.03125)
    assert torch.all(buffer[-16:] == -99).item()


@_GFX1151
def test_auto_general_plan_graph_replay(monkeypatch):
    from aiter.ops.flydsl import gemm_mxfp4_w4a16_config

    def forbid_lookup(*args, **kwargs):
        raise AssertionError("Automatic general selection consulted a tuned table")

    monkeypatch.setattr(gemm_mxfp4_w4a16_config, "_read_tuned_configs", forbid_lookup)
    monkeypatch.setattr(gemm_mxfp4_w4a16_config, "_read_transfer_ranges", forbid_lookup)
    a, prepared, reference = _inputs(11, 137, 94)
    out = flydsl_gemm_mxfp4_w4a16(a, prepared, general_schedules=True)
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_gemm_mxfp4_w4a16(a, prepared, out=out, general_schedules=True)
    a.neg_()
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out, -reference, rtol=0.016, atol=0.03125)


@_GFX1151
@pytest.mark.parametrize(
    "shape,right_in_registers",
    [((5, 1, 2), False), ((33, 67, 70), True), ((29, 127, 94), False)],
)
def test_repacked_partial_k(shape, right_in_registers):
    a, prepared, reference = _inputs(*shape)
    prepared = replace(
        prepared,
        packed=_split_nibble_words(prepared.packed).contiguous(),
        split_nibbles=True,
    )
    config = replace(
        _heuristic_config(*shape, 40), right_in_registers=right_in_registers
    )
    out = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config, general_schedules=True)
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_gemm_mxfp4_w4a16(
            a, prepared, out=out, config=config, general_schedules=True
        )
    for activation, expected in ((1, reference), (-1, -reference)):
        if activation < 0:
            a.neg_()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)


@_GFX1151
@pytest.mark.parametrize("k,lds_buffers", [(70, 1), (224, 2)])
def test_split_k_graph_replays(k, lds_buffers):
    shape = (3, 33, k)
    a, prepared, reference = _inputs(*shape)
    config = replace(
        select_mxfp4_w4a16_config("gfx1151", *shape, 40),
        split_k=4,
        lds_buffers=lds_buffers,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(stream):
        # Compile before capture. The two graphs and eager use independent scratch.
        flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
            graphs.append((graph, result))
    torch.cuda.current_stream().wait_stream(stream)
    for sign in (-1, 1):
        prepared.packed.bitwise_xor_(0x88)
        torch.testing.assert_close(
            flydsl_gemm_mxfp4_w4a16(a, prepared, config=config),
            sign * reference,
            rtol=0.016,
            atol=0.03125,
        )
        for graph, out in reversed(graphs):
            graph.replay()
            torch.testing.assert_close(out, sign * reference, rtol=0.016, atol=0.03125)


@_GFX1151
@pytest.mark.parametrize("k", (382, 416))
@pytest.mark.parametrize("row_mode", (True, "tiles"))
def test_runtime_m_graph_replays(k, row_mode):
    n = 95
    a, prepared, reference = _inputs(97, n, k)
    cfg = MXFP4W4A16Config(
        group_tile_m=16, group_tile_n=32, stage_k=64, waves_per_group_n=1,
        traversal_group_m=3, split_k=3, k_unroll=2, left_in_registers=False,
        serpentine_traversal=prepared.split_nibbles,
    )
    options = {"config": cfg, "general_schedules": True, "runtime_m": row_mode}
    graphs = []
    compiled = {}
    for m in (1, 49, 97, 27, 14, 55):
        storage = torch.full((m * n + 16,), -99.0, dtype=a.dtype, device=a.device)
        out = storage[:-16].view(m, n)
        flydsl_gemm_mxfp4_w4a16(a[:m], prepared, out=out, **options)
        torch.testing.assert_close(out, reference[:m], rtol=0.016, atol=0.03125)
        kernel_rows = ((m + 15) // 16) * 16 if row_mode == "tiles" else RUNTIME_M
        key = (a.device, (kernel_rows, n, k), cfg, False, prepared.split_nibbles, False, False)
        handle = launch_mxfp4_w4a16._cf_by_specialization[key]
        assert handle is compiled.setdefault(kernel_rows, handle)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl_gemm_mxfp4_w4a16(a[:m], prepared, out=out, **options)
        graphs.append((m, graph, out, storage))
    a.neg_()
    for m, graph, out, storage in reversed(graphs):
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, -reference[:m], rtol=0.016, atol=0.03125)
        assert torch.all(storage[-16:] == -99).item()


@_GFX1151
@pytest.mark.parametrize(
    "shape,schedule",
    [
        ((37, 93, 288), {"split_k": 4, "last_split_partial_bypass": True}),
        (
            (517, 127, 5120),
            {
                "stage_k": 64,
                "split_k": 4,
                "wave_groups_m": 2,
                "last_split_partial_bypass": True,
            },
        ),
        ((3, 127, 192), {"shared_b_scale_table": True, "compact_m_partials": True}),
        (
            (5, 191, 320),
            {
                "stage_k": 16,
                "group_tile_n": 64,
                "shared_b_scale_table": True,
                "compact_m_partials": True,
            },
        ),
        ((1, 155, 224), {"wave_groups_n": 2, "compact_m_partials": True}),
        (
            (4, 67, 288),
            {"group_tile_n": 16, "wave_groups_n": 2, "split_k": 3, "compact_m_partials": True,
             "vector_m_partials": True, "left_in_registers": False, "right_in_registers": True},
        ),
        (
            (8, 111, 352),
            {"group_tile_n": 16, "wave_groups_n": 4, "split_k": 5, "compact_m_partials": True,
             "vector_m_partials": True, "left_in_registers": False, "right_in_registers": True},
        ),
        (
            (7, 273, 320),
            {"wave_groups_n": 4, "b_scale_reuse4": True, "compact_m_partials": True},
        ),
        (
            (73, 155, 352),
            {
                "group_tile_m": 64,
                "waves_per_group_n": 2,
                "left_in_registers": False,
                "b_channel_owner": "lower",
            },
        ),
        (
            (131, 297, 448),
            {
                "group_tile_m": 128,
                "group_tile_n": 128,
                "waves_per_group_m": 2,
                "waves_per_group_n": 4,
                "left_in_registers": False,
                "b_channel_owner": "upper",
                "hoist_b_scale_guard": True,
                "b_decode_prefetch": True,
            },
        ),
        (
            (129, 77, 320),
            {
                "group_tile_m": 64,
                "waves_per_group_n": 2,
                "split_k": 1,
                "left_in_registers": False,
                "split_m_tail": True,
            },
        ),
        ((5, 29, 278), {"split_k": 9}),
        ((97, 155, 352), {"fence_stage_loads": True}),
        ((97, 155, 346), {"fence_stage_loads": True}),
        ((65, 131, 160), {"column_shift_per_row": 2, "traversal_group_m": 2, "serpentine_traversal": True}),
        ((95, 163, 162), {"column_shift_per_row": 3, "fence_stage_loads": True, "split_k": 4}),
        (
            (97, 109, 258),
            {"group_tile_m": 48, "group_tile_n": 96, "waves_per_group_n": 3,
             "left_in_registers": False, "split_k": 3, "fence_stage_loads": True},
        ),
        (
            (193, 147, 320),
            {"group_tile_m": 96, "group_tile_n": 96, "waves_per_group_m": 3, "waves_per_group_n": 2,
             "left_in_registers": False, "b_decode_prefetch": True, "b_decode_scale_reuse": True},
        ),
        (
            (83, 109, 160),
            {"group_tile_m": 80, "group_tile_n": 80, "waves_per_group_n": 5,
             "left_in_registers": False, "lds_buffers": 2, "column_shift_per_row": 1},
        ),
        (
            (113, 139, 256),
            {"group_tile_m": 112, "group_tile_n": 112, "waves_per_group_m": 7,
             "left_in_registers": False, "split_k": 3},
        ),
        ((17, 67, 96), {"b_decode_prefetch": True, "b_decode_scale_reuse": True}),
        ((19, 77, 160), {"right_in_registers": True, "b_decode_interleave": True}),
        ((13, 273, 128), {"wave_groups_n": 2, "b_scale_reuse4": True}),
        (
            (67, 155, 224),
            {
                "group_tile_n": 128,
                "waves_per_group_n": 4,
                "b_decode_prefetch": True,
                "b_scale_reuse4": True,
            },
        ),
        (
            (19, 77, 160),
            {
                "right_in_registers": True,
                "b_decode_interleave": True,
                "cooperative_direct_b": True,
            },
        ),
    ],
)
def test_general_schedule_graph_replays(shape, schedule):
    a, prepared, reference = _inputs(*shape)
    config = MXFP4W4A16Config(
        k_unroll=2,
        **({"stage_k": 32, "group_tile_n": 32, "waves_per_group_n": 1, "split_k": 2} | schedule),
    )
    options = {"config": config, "general_schedules": True}
    actual = flydsl_gemm_mxfp4_w4a16(a, prepared, **options)
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = flydsl_gemm_mxfp4_w4a16(a, prepared, **options)
    for sign in (1, -1, 1):
        if sign == -1:
            prepared.packed.bitwise_xor_(0x88)
        graph.replay()
        torch.testing.assert_close(actual, sign * reference, rtol=0.016, atol=0.03125)
        if sign == -1:
            prepared.packed.bitwise_xor_(0x88)


@_GFX1151
@pytest.mark.parametrize("b_lds_mode", B_LDS_MODES)
@pytest.mark.parametrize("k", (94, 96))
def test_cooperative_lds_layouts(b_lds_mode, k):
    shape = (33, 67, k)
    a, prepared, reference = _inputs(*shape)
    config = replace(
        select_mxfp4_w4a16_config("gfx1151", *shape, 40),
        group_tile_m=32,
        group_tile_n=64,
        stage_k=64,
        waves_per_group_n=4,
        left_in_registers=False,
        split_k=2,
        b_lds_mode=b_lds_mode,
    )
    actual = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)


@_GFX1151
@pytest.mark.parametrize("k_unroll,right_in_registers", [(1, False), (2, True)])
def test_double_buffered_repacked(k_unroll, right_in_registers):
    shape = (33, 67, 224)
    a, prepared, reference = _inputs(*shape)
    config = replace(
        select_mxfp4_w4a16_config("gfx1151", *shape, 40),
        group_tile_m=32,
        group_tile_n=64,
        stage_k=32,
        waves_per_group_n=4,
        split_k=2,
        k_unroll=k_unroll,
        left_in_registers=False,
        right_in_registers=right_in_registers,
        lds_buffers=2,
    )
    actual = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)


@_GFX1151
@pytest.mark.parametrize(
    "left_in_registers,right_in_registers", [(True, True), (False, True), (True, False)]
)
def test_legacy_prepared_layout(left_in_registers, right_in_registers):
    shape = (3, 33, 38)
    a, prepared, reference = _inputs(*shape)
    m, n, k = shape
    word_count = (k + 7) // 8
    checkpoint = prepared.packed.transpose(0, 1).reshape(n, word_count * 4)[:, : k // 2]
    packed_k_rows = checkpoint.T.contiguous()
    codes = torch.stack((packed_k_rows & 15, packed_k_rows >> 4), dim=1).reshape(-1)
    legacy = PreparedMXFP4Weight(codes[::2] | (codes[1::2] << 4), prepared.scales, n, k)
    config = replace(
        select_mxfp4_w4a16_config("gfx1151", m, n, k, 40),
        left_in_registers=left_in_registers,
        right_in_registers=right_in_registers,
        b_lds_mode="padding_swizzle",
    )
    for weight in (prepared, legacy):
        actual = flydsl_gemm_mxfp4_w4a16(a, weight, config=config)
        torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)


def test_tuned_kernel_families():
    from aiter.ops.flydsl.gemm_mxfp4_w4a16 import _select_launch
    from aiter.ops.flydsl.kernels.gemm.mxfp4_w4a16.rdna3 import mxfp4_w4a16

    launches = {
        "general": mxfp4_w4a16.launch_mxfp4_w4a16,
        "compact": mxfp4_w4a16.launch_compact,
        "pipeline": mxfp4_w4a16.launch_pipeline,
    }
    seen = set()
    for n, k in _QWEN_PROJECTIONS:
        for m, config in _read_tuned_configs("gfx1151", n, k).items():
            launch, _ = _select_launch((m, n, k), config, False, True, False, None, True)
            assert launch is launches[config.family]
            seen.add(config.family)
    assert seen == set(launches)


def test_cache_search_covers_measured_phases():
    from aiter.ops.flydsl.gemm_mxfp4_w4a16_search import cache_phase_candidates

    for m in (16, 32):
        shape = (m, 5120, 6144)
        selected = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
        seed = replace(selected, k_unroll=2, right_cache_hot_stages=0, right_cache_phase_length=4)
        shortlist = set(cache_phase_candidates(shape, seed))
        sweep = set(cache_phase_candidates(shape, seed, exhaustive=True))
        assert selected in shortlist < sweep
        assert len(sweep) == 10
        for candidate in sweep:
            validate_config(candidate, shape)
        assert not list(cache_phase_candidates(shape, replace(seed, stage_k=64)))


def test_resident_weight_traversal_search():
    from aiter.ops.flydsl.gemm_mxfp4_w4a16_search import traversal_candidates

    shape = (1024, 5120, 6144)
    config = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
    choices = set(traversal_candidates(shape, config, 40))
    assert {c.traversal_group_m for c in choices} == {1, 2, 4}
    assert config not in choices
    assert not list(traversal_candidates((1024, 34816, 5120), config, 40))
    for candidate in choices:
        validate_config(candidate, shape)


@_GFX1151
@pytest.mark.parametrize("m", (16, 23, 32))
def test_phased_default_graph_replay(m):
    a, prepared, expected = _inputs(m, 5120, 6144)
    result = flydsl_gemm_mxfp4_w4a16(a, prepared)
    torch.testing.assert_close(result, expected, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_gemm_mxfp4_w4a16(a, prepared, out=result)
    a.neg_()
    graph.replay()
    torch.testing.assert_close(result, -expected, rtol=0.016, atol=0.03125)
