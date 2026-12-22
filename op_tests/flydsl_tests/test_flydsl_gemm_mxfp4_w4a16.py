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
from aiter.ops.flydsl.gemm_mxfp4_w4a16 import (
    RUNTIME_M,
    _split_nibble_words,
    launch_mxfp4_w4a16,
)
from aiter.ops.flydsl.gemm_mxfp4_w4a16_config import (
    B_LDS_MODES,
    MXFP4W4A16Config,
    _heuristic_config,
    select_mxfp4_w4a16_config,
    validate_config,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

_GFX1151 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or get_gfx_runtime_for_device() != "gfx1151",
    reason="Requires gfx1151",
)

_ROWS = [2**power for power in range(14)] + [3, 17, 33, 65, 129, 257, 513, 768, 2049]
_QWEN_PROJECTIONS = (
    (34816, 5120),
    (5120, 17408),
    (16384, 5120),
    (96, 5120),
    (14336, 5120),
    (5120, 6144),
)


@pytest.mark.parametrize("n,k", _QWEN_PROJECTIONS + ((8192, 4096), (12288, 8192)))
def test_shape_selector(n, k):
    for m in _ROWS:
        config = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
        validate_config(config, (m, n, k))
        select_mxfp4_w4a16_config.cache_clear()
        assert select_mxfp4_w4a16_config("gfx1151", m, n, k, 40) == config


@pytest.mark.parametrize("m,n,k", [(1, 5120, 1022), (257, 8193, 4096), (19, 96, 256)])
def test_fallback_geometry(m, n, k):
    assert select_mxfp4_w4a16_config("gfx1151", m, n, k, 40) == _heuristic_config(m, n, k, 40)


@pytest.mark.parametrize(
    "m,rows",
    [(33, 48), (64, 64), (65, 80), (96, 96), (129, 160), (192, 192),
     (289, 160), (384, 192), (640, 128), (896, 128)],
)
def test_prefill_row_coverage(m, rows):
    config = select_mxfp4_w4a16_config("gfx1151", m, 14336, 5120, 40)
    assert config.group_tile_m == rows
    assert config.split_k == 1
    assert config.shared_b_scale_table == (m <= 96)


@pytest.mark.parametrize("n", [14336, 16384])
def test_attention_short_row_unroll(n):
    for m, unroll in [(48, 2), (49, 4), (63, 4), (64, 2), (65, 2)]:
        config = select_mxfp4_w4a16_config("gfx1151", m, n, 5120, 40)
        assert config.k_unroll == unroll


@pytest.mark.parametrize(
    "n,k,use_short_tile",
    [(5120, 6144, True), (34816, 5120, True), (5120, 17408, True),
     (14336, 5120, True), (6144, 17408, False), (16384, 5120, True)],
)
def test_seven_fragment_prefill(n, k, use_short_tile):
    for m in (96, 97, 112, 113):
        cfg = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
        assert (cfg.group_tile_m == 112) == (use_short_tile and 96 < m <= 112)


def test_short_prefill_grid_boundaries():
    for n, compact in [(30720, False), (30784, True), (35808, False), (35840, True), (35904, False)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 64, n, 5120, 40)
        assert (cfg.family == "compact") == compact
    for n, half in [(15360, False), (15392, True), (17920, True), (17952, False)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 80, n, 5120, 40)
        assert cfg.shared_b_scale_table and (cfg.stage_k == 16) == half
        assert cfg.hoist_b_scale_guard == half
    for n, splits in [(5760, 2), (5792, 1)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 112, n, 6144, 40)
        assert cfg.split_k == splits
    for n, waves in [(16352, 4), (16384, 7), (17888, 7), (17920, 4)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 112, n, 5120, 40)
        assert cfg.waves_per_group_m == waves
    grouped = select_mxfp4_w4a16_config("gfx1151", 112, 14336, 5120, 40, grouped_words=True)
    assert grouped.family == "compact"


def test_prefill_k_partitions():
    for m in (64, 80, 96, 112, 128):
        cfg = select_mxfp4_w4a16_config("gfx1151", m, 5120, 17408, 40)
        assert cfg.split_k == 2
    for k, hot_stages in [(17408, 0), (17440, 1)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 64, 5120, k, 40)
        assert cfg.right_cache_hot_stages == hot_stages
    for k, stagger in [(6144, True), (17408, True), (17440, False)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 128, 5120, k, 40)
        assert cfg.fence_stage_loads == stagger
    assert select_mxfp4_w4a16_config("gfx1151", 80, 5120, 16384, 40).split_k == 1


def test_prefill_tail_selection():
    for m, n, rows, split in [
        (193, 14336, 128, True), (224, 16384, 224, False),
        (225, 14336, 256, False), (385, 5120, 128, True),
        (448, 14336, 128, True), (449, 14336, 256, False),
        (1024, 14336, 256, False), (1025, 14336, 128, True),
    ]:
        cfg = select_mxfp4_w4a16_config("gfx1151", m, n, 5120, 40)
        assert (cfg.group_tile_m, cfg.split_m_tail) == (rows, split)


@pytest.mark.parametrize(
    "m,n,k,columns,waves",
    [
        (1, 96, 5120, 8, 8),
        (2, 96, 5120, 8, 10),
        (4, 96, 5120, 4, 10),
        (4, 5120, 6144, 32, 4),
        (8, 5120, 6144, 32, 6),
    ],
)
def test_dot2_schedule(m, n, k, columns, waves):
    cfg = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
    assert cfg.family == "dot2"
    assert (cfg.group_tile_m, cfg.group_tile_n) == (m, columns)
    assert cfg.split_k_in_workgroup and cfg.split_k == waves
    assert cfg.lds_bytes == (waves - 1) * m * columns * 4
    for shape in [(m + 1, n, k), (m, n - 1, k), (m, n, k - 32)]:
        with pytest.raises(ValueError, match="dot2"):
            validate_config(cfg, shape)
    for override in ({"split_k": 1}, {"left_in_registers": False}, {"b_scale_reuse4": True}):
        with pytest.raises(ValueError, match="dot2"):
            validate_config(replace(cfg, **override), (m, n, k))


def test_dot2_boundaries():
    for shape in [(9, 96, 5120), (9, 5120, 6144), (1, 96, 5152), (1, 5120, 6176),
                  (1, 5120, 17408), (2, 14336, 5120), (4, 16384, 5120), (8, 34816, 5120)]:
        assert select_mxfp4_w4a16_config("gfx1151", *shape, 40).family != "dot2"
    grouped = select_mxfp4_w4a16_config("gfx1151", 1, 5120, 6144, 40, grouped_words=True)
    assert grouped.family == "compact"


def test_narrow_workgroup_split_limits():
    shape = (48, 96, 5120)
    cfg = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
    assert cfg.split_k_in_workgroup and cfg.split_k == 16
    assert cfg.lds_bytes == 15 * 1024
    for other in [(49, 96, 5120), (48, 64, 5120), (48, 96, 2048), (48, 96, 5152)]:
        assert select_mxfp4_w4a16_config("gfx1151", *other, 40).split_k == 8
    for override in ({"split_k": 17}, {"group_tile_m": 32}, {"right_in_registers": False}):
        with pytest.raises(ValueError, match="Workgroup split-K"):
            validate_config(replace(cfg, **override), shape)


def test_narrow_register_tiles():
    for m, rows in [(48, 16), (49, 32), (96, 32), (97, 48), (128, 48), (129, 48), (145, 32),
                    (192, 32), (193, 48), (288, 48), (289, 32)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", m, 96, 5120, 40)
        assert cfg.split_k_in_workgroup and cfg.group_tile_m == rows
        assert cfg.right_in_registers == (m <= 288)
    for k in (4096, 5152):
        assert select_mxfp4_w4a16_config("gfx1151", 128, 96, k, 40).group_tile_m == 32


def test_deep_k_split_depends_on_grid_coverage():
    for m, split in [(192, 2), (384, 1)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", m, 5120, 17408, 40)
        assert cfg.split_k == split


@pytest.mark.parametrize("operand,expected", [("a", 192 * 64 + 128 * 72), ("b", 192 * 72 + 128 * 64)])
def test_xor_operand_storage(operand, expected):
    shape = (192, 14336, 5120)
    cfg = replace(select_mxfp4_w4a16_config("gfx1151", *shape, 40), xor_lds=operand)
    assert validate_config(cfg, shape).lds_bytes == 2 * expected
    for override in ({"stage_k": 32}, {"lds_buffers": 2}, {"fragment_major_lds": "b"}):
        with pytest.raises(ValueError, match="XOR"):
            validate_config(replace(cfg, **override), shape)


@pytest.mark.parametrize(
    "shape,operand",
    [((192, 14336, 5120), "a"), ((384, 34816, 5120), "b"),
     ((384, 5120, 6144), ""), ((192, 5120, 17408), ""),
     ((256, 5120, 6144), "b"), ((1024, 5120, 17408), "b")],
)
def test_selected_xor_layout(shape, operand):
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40).xor_lds == operand


def test_unknown_projection_uses_heuristic():
    shape = (83, 3072, 2048)
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40) == _heuristic_config(*shape, 40)


@pytest.mark.parametrize(
    "shape,tile_n,stage_k,groups_n,split",
    [((13, 7680, 6016), 32, 32, 4, 2), ((64, 34816, 5120), 64, 16, 1, 1),
     ((80, 16384, 5120), 32, 16, 1, 1)],
)
def test_shared_scale_table_requires_unrolling(shape, tile_n, stage_k, groups_n, split):
    config = MXFP4W4A16Config(
        group_tile_n=tile_n, stage_k=stage_k, waves_per_group_n=1, wave_groups_n=groups_n,
        split_k=split, k_unroll=2, shared_b_scale_table=True,
    )
    validate_config(config, shape)
    with pytest.raises(ValueError, match="shared B scale table"):
        validate_config(replace(config, k_unroll=1), shape)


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
    "m,n,k", [
        (1, 96, 5120), (23, 96, 1024), (769, 96, 1024),
        (3, 5120, 1024), (33, 5120, 1024), (257, 5120, 1024), (513, 10240, 1024),
        (47, 10240, 1024), (77, 5120, 1024), (95, 5120, 1024),
        (64, 34816, 1024), (67, 16384, 1024), (89, 14336, 1024), (99, 16384, 1024),
        (119, 5120, 1024), (127, 96, 5120),
        (151, 5120, 1024), (183, 5120, 1024), (297, 5120, 1024),
        (363, 5120, 1024), (627, 5120, 1024),
        (53, 96, 5120), (261, 96, 5120), (109, 5120, 1024), (211, 16384, 1024),
        (405, 5120, 1024), (1025, 10240, 1024),
        (105, 10240, 1024), (107, 15360, 1024), (233, 15360, 1024),
        (3, 33, 38), (29, 127, 250), (5, 1, 2)]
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
@pytest.mark.parametrize(
    "m,n,k,index",
    [
        (1, 5120, 1024, 0),
        (64, 5120, 10240, 23),
        (64, 34816, 1024, 15),
        (65, 16384, 1024, 31),
        (81, 10240, 1024, 8),
    ],
)
def test_scale_bytes(m, n, k, index):
    # One nonzero activation isolates every E2M1 code at every E8M0 scale.
    channels = torch.arange(n)
    codes = channels % 16
    exponents = (channels // 16) % 256
    packed = torch.zeros((n, k // 2), dtype=torch.uint8)
    scales = torch.full((n, k // 32), 127, dtype=torch.uint8)
    packed[:, index // 2] = codes << (4 * (index % 2))
    scales[:, 0] = exponents
    prepared = prepare_gemm_mxfp4_w4a16_weight(packed.cuda(), scales.cuda())
    a = torch.zeros((m, k), dtype=torch.bfloat16, device=prepared.packed.device)
    a[:, index] = 1
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[codes & 7]
    signed = torch.where(codes & 8 != 0, -values, values)
    expected = (signed * (exponents.float() - 127).exp2()).bfloat16()
    # gfx1151 BF16 dot and WMMA both flush subnormal operands to zero.
    expected[expected.abs() < torch.finfo(torch.bfloat16).tiny] = 0
    expected[exponents == 255] = float("nan")
    actual = flydsl_gemm_mxfp4_w4a16(a, prepared)
    torch.testing.assert_close(actual.cpu(), expected.expand(m, n), atol=0, rtol=0, equal_nan=True)


@_GFX1151
def test_dot2_grouped_weights_keep_compact_schedule():
    m, n, k = 2, 5120, 1024
    a, prepared, reference = _inputs(m, n, k)
    grouped = replace(
        prepared,
        packed=prepared.packed.view(k // 32, 4, n, 4).transpose(1, 2).reshape(k // 32, n, 16),
        grouped_words=True,
    )
    actual = flydsl_gemm_mxfp4_w4a16(a, grouped)
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)
    config = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
    with pytest.raises(ValueError, match="Grouped words"):
        flydsl_gemm_mxfp4_w4a16(a, grouped, config=config)


@_GFX1151
@pytest.mark.parametrize(
    "shape",
    [(1, 96, 5120), (2, 96, 5120), (7, 96, 5120), (4, 5120, 4096), (8, 5120, 3456)],
)
def test_dot2_offset_views_and_graphs(shape):
    m, n, k = shape
    a, prepared, reference = _inputs(*shape)
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40).family == "dot2"
    unaligned = a.new_empty(m * k + 1)[1:].view_as(a)
    unaligned.copy_(a)
    graphs = []
    for x in (a, unaligned):
        storage = a.new_full((m * n + 2,), -99)
        out = storage[1:-1].view(m, n)
        assert flydsl_gemm_mxfp4_w4a16(x, prepared, out=out) is out
        torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flydsl_gemm_mxfp4_w4a16(x, prepared, out=out)
        graphs.append((graph, out, storage))
    prepared.packed.bitwise_xor_(0x88)
    for graph, out, storage in graphs:
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, -reference, rtol=0.016, atol=0.03125)
        assert storage[0].item() == storage[-1].item() == -99


@_GFX1151
@pytest.mark.parametrize("shape", [(11, 137, 94), (17, 96, 5120), (48, 128, 3072)])
def test_default_graph_replay(shape):
    a, prepared, reference = _inputs(*shape)
    out = flydsl_gemm_mxfp4_w4a16(a, prepared)
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_gemm_mxfp4_w4a16(a, prepared, out=out)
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
    out = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_gemm_mxfp4_w4a16(
            a, prepared, out=out, config=config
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
    options = {"config": cfg, "runtime_m": row_mode}
    graphs = []
    compiled = {}
    for m in (1, 49, 97, 27, 14, 55):
        storage = torch.full((m * n + 16,), -99.0, dtype=a.dtype, device=a.device)
        out = storage[:-16].view(m, n)
        flydsl_gemm_mxfp4_w4a16(a[:m], prepared, out=out, **options)
        torch.testing.assert_close(out, reference[:m], rtol=0.016, atol=0.03125)
        kernel_rows = ((m + 15) // 16) * 16 if row_mode == "tiles" else RUNTIME_M
        key = (a.device, (kernel_rows, n, k), cfg, False, prepared.split_nibbles, False)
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
        *[
            (
                (173, 157, 608),
                {
                    "stage_k": 64,
                    "group_tile_m": 128,
                    "group_tile_n": 128,
                    "waves_per_group_m": 2,
                    "waves_per_group_n": 4,
                    "left_in_registers": False,
                    "b_decode_prefetch": True,
                    "b_decode_scale_reuse": True,
                    "b_lds_mode": "padding_swizzle",
                    "xor_lds": operand,
                },
            )
            for operand in ("a", "b")
        ],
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
        (
            (121, 157, 320),
            {"group_tile_m": 128, "group_tile_n": 64, "waves_per_group_m": 2,
             "shared_b_scale_table": True, "hoist_b_scale_guard": True, "fence_stage_loads": True},
        ),
        (
            (109, 151, 352),
            {"group_tile_m": 112, "group_tile_n": 64, "waves_per_group_n": 2,
             "left_in_registers": False, "b_decode_prefetch": True, "b_scale_reuse4": True},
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
    options = {"config": config}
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
@pytest.mark.parametrize("owner", ["lower", "upper"])
def test_half_wave_channel_owner(owner):
    a, prepared, reference = _inputs(112, 157, 320)
    cfg = MXFP4W4A16Config(
        group_tile_m=112, group_tile_n=112, stage_k=32, waves_per_group_m=7,
        waves_per_group_n=1, split_k=1, k_unroll=1, b_channel_owner=owner,
        b_decode_prefetch=True, b_lds_mode="padding_swizzle", right_cache_modifier=4,
    )
    out = flydsl_gemm_mxfp4_w4a16(a, prepared, config=cfg)
    torch.testing.assert_close(out, reference, rtol=0.016, atol=0.03125)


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


def test_selected_kernel_families():
    from aiter.ops.flydsl.gemm_mxfp4_w4a16 import _select_launch, launch_dot2
    from aiter.ops.flydsl.kernels.gemm.mxfp4_w4a16.rdna3 import mxfp4_w4a16

    launches = {
        "dot2": launch_dot2,
        "general": mxfp4_w4a16.launch_mxfp4_w4a16,
        "compact": mxfp4_w4a16.launch_compact,
        "pipeline": mxfp4_w4a16.launch_pipeline,
    }
    seen = set()
    for n, k in _QWEN_PROJECTIONS:
        for m in _ROWS:
            config = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
            launch, _ = _select_launch(config, False, True, False, None)
            assert launch is launches[config.family]
            seen.add(config.family)
    assert seen == set(launches)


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


@benchmark()
def benchmark_default(m, n, k):
    a, prepared, reference = _inputs(m, n, k)
    out = torch.empty_like(reference)
    nbytes = 2 * m * (k + n) + prepared.packed.numel() + prepared.scales.numel()
    result = {"gfx": get_gfx_runtime_for_device()}
    candidates = {"flydsl": lambda: flydsl_gemm_mxfp4_w4a16(a, prepared, out=out)}
    for name, run in candidates.items():
        actual, us = run_perftest(run, testGraph=True)
        err = checkAllclose(reference.float(), actual.float(), rtol=0.016, atol=0.03125)
        assert err == 0
        result[f"{name} us"] = us
        result[f"{name} TFLOPS"] = 2 * m * n * k / us / 1e6
        result[f"{name} TB/s"] = nbytes / us / 1e6
        result[f"{name} err"] = err
    return result


def main():
    import argparse

    import pandas as pd

    import aiter

    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--mnk", type=int, nargs=3, action="append")
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx_runtime_for_device() != "gfx1151":
        return
    shapes = args.mnk or [(1, 96, 5120), (4, 5120, 6144), (256, 14336, 5120)]
    results = pd.DataFrame(benchmark_default(*shape) for shape in shapes)
    aiter.logger.info("MXFP4 W4A16\n%s", results.to_markdown(index=False))


if __name__ == "__main__":
    main()
