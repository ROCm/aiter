# SPDX-License-Identifier: MIT

"""Config, layout and gfx1151 correctness coverage for dense MXFP4 GEMM."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl")

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.flydsl import (
    PreparedMXFP4Weight,
    Rdna3Mxfp4W4a16Dot2Config,
    Rdna3Mxfp4W4a16GeneralConfig,
    Rdna3Mxfp4W4a16PipelineConfig,
    flydsl_gemm_mxfp4_w4a16,
    prepare_gemm_mxfp4_w4a16_weight,
)
from aiter.ops.flydsl.gemm_mxfp4_w4a16 import (
    _WMMA_KERNELS,
    RUNTIME_M,
    _allocate_workspace,
    _launch_wmma,
    select_mxfp4_w4a16_config,
)
from aiter.ops.flydsl.kernels.gemm.mxfp4_w4a16.selector.gfx1151 import _heuristic_config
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


def test_gfx1100_has_no_tuned_selector():
    with pytest.raises(ValueError, match="requires gfx1151, got gfx1100"):
        select_mxfp4_w4a16_config("gfx1100", 128, 14336, 5120, 96)


@_GFX1151
def test_gfx1100_cannot_launch_gfx1151_kernels(monkeypatch):
    a, prepared, _ = _inputs(128, 128, 256)
    config = select_mxfp4_w4a16_config("gfx1151", 128, 128, 256, 40)
    monkeypatch.setattr(
        "aiter.ops.flydsl.gemm_mxfp4_w4a16.get_gfx_runtime_for_device",
        lambda device: "gfx1100",
    )
    for schedule in (None, config):
        with pytest.raises(RuntimeError, match="requires gfx1151, got gfx1100"):
            flydsl_gemm_mxfp4_w4a16(a, prepared, config=schedule)


@pytest.mark.parametrize("n,k", _QWEN_PROJECTIONS + ((8192, 4096), (12288, 8192)))
def test_shape_selector(n, k):
    for m in _ROWS:
        config = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
        config.validate((m, n, k))
        select_mxfp4_w4a16_config.cache_clear()
        assert select_mxfp4_w4a16_config("gfx1151", m, n, k, 40) == config


@pytest.mark.parametrize("m,n,k", [(1, 5120, 992), (257, 8193, 4096), (19, 96, 256)])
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
    assert (config.b_decode_mode == "shared") == (m <= 96)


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
    for n, four_words in [(30720, False), (30784, True), (35808, False), (35840, True), (35904, False)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 64, n, 5120, 40)
        assert (cfg.b_decode_mode == "prefetch4") == four_words
    for n, half in [(15360, False), (15392, True), (17920, True), (17952, False)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 80, n, 5120, 40)
        assert cfg.b_decode_mode == "shared" and (cfg.stage_k == 16) == half
        assert cfg.hoist_b_scale_guard == half
    for n, splits in [(5760, 2), (5792, 1)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 112, n, 6144, 40)
        assert cfg.split_k == splits
    for n, waves in [(16352, 4), (16384, 7), (17888, 7), (17920, 4)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 112, n, 5120, 40)
        assert cfg.waves_per_group_m == waves


@pytest.mark.parametrize("m,stored_rows", [(1, 1), (3, 4), (8, 8)])
def test_tiny_split_k_workspace(m, stored_rows):
    # K is aligned to a scale block but does not divide evenly across dot2 waves.
    shape = (m, 5120, 1056)
    cfg = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
    assert isinstance(cfg, Rdna3Mxfp4W4a16GeneralConfig) and cfg.b_decode_mode == "shared"
    assert cfg.split_k_mode == "compact"
    partials, _ = _allocate_workspace("cpu", shape, cfg)
    assert partials.numel() == stored_rows * shape[1] * cfg.split_k


def test_wmma_config_options_are_kernel_specific():
    with pytest.raises(TypeError):
        Rdna3Mxfp4W4a16GeneralConfig(wmma_a_pipeline=True)
    with pytest.raises(TypeError):
        Rdna3Mxfp4W4a16PipelineConfig(split_k_mode="compact")
    shape = (64, 128, 256)
    with pytest.raises(ValueError, match="decode"):
        Rdna3Mxfp4W4a16GeneralConfig(b_decode_mode="prefetch2").validate(shape)
    with pytest.raises(ValueError, match="prefetch"):
        Rdna3Mxfp4W4a16PipelineConfig(b_decode_mode="shared").validate(shape)


def test_prefill_k_partitions():
    for m in (64, 80, 96, 112, 128):
        cfg = select_mxfp4_w4a16_config("gfx1151", m, 5120, 17408, 40)
        assert cfg.split_k == 2
    for k, hot_stages in [(17408, 0), (17440, 1)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", 64, 5120, k, 40)
        assert cfg.right_cache_hot_stages == hot_stages
    for k in (6144, 17408):
        cfg = select_mxfp4_w4a16_config("gfx1151", 128, 5120, k, 40)
        assert isinstance(cfg, Rdna3Mxfp4W4a16GeneralConfig)
        assert cfg.fence_stage_loads
    cfg = select_mxfp4_w4a16_config("gfx1151", 128, 5120, 17440, 40)
    assert isinstance(cfg, Rdna3Mxfp4W4a16PipelineConfig)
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
    assert isinstance(cfg, Rdna3Mxfp4W4a16Dot2Config)
    assert (cfg.group_tile_m, cfg.group_tile_n) == (m, columns)
    assert cfg.split_k == waves
    assert cfg.lds_bytes == (waves - 1) * m * columns * 4
    for shape in [(m + 1, n, k), (m, n - 1, k), (m, n, k - 32)]:
        with pytest.raises(ValueError, match="dot2"):
            cfg.validate(shape)
    with pytest.raises(ValueError, match="dot2"):
        replace(cfg, split_k=1).validate((m, n, k))
    for override in ({"left_in_registers": False}, {"b_decode_mode": "prefetch4"}):
        with pytest.raises(TypeError):
            replace(cfg, **override)


def test_dot2_boundaries():
    for shape in [(9, 96, 5120), (9, 5120, 6144), (1, 96, 5152), (1, 5120, 6176),
                  (1, 5120, 17408), (2, 14336, 5120), (4, 16384, 5120), (8, 34816, 5120)]:
        assert not isinstance(select_mxfp4_w4a16_config("gfx1151", *shape, 40), Rdna3Mxfp4W4a16Dot2Config)


def test_narrow_workgroup_split_limits():
    shape = (48, 96, 5120)
    cfg = select_mxfp4_w4a16_config("gfx1151", *shape, 40)
    assert cfg.split_k_mode == "workgroup" and cfg.split_k == 16
    assert cfg.lds_bytes == 15 * 1024
    for other in [(49, 96, 5120), (48, 64, 5120), (48, 96, 2048), (48, 96, 5152)]:
        assert select_mxfp4_w4a16_config("gfx1151", *other, 40).split_k == 8
    for override in ({"split_k": 17}, {"group_tile_m": 32}, {"right_in_registers": False}):
        with pytest.raises(ValueError, match="Workgroup split-K"):
            replace(cfg, **override).validate(shape)


def test_narrow_register_tiles():
    for m, rows in [(48, 16), (49, 32), (96, 32), (97, 48), (128, 48), (129, 48), (145, 32),
                    (192, 32), (193, 48), (288, 48), (289, 32)]:
        cfg = select_mxfp4_w4a16_config("gfx1151", m, 96, 5120, 40)
        assert cfg.split_k_mode == "workgroup" and cfg.group_tile_m == rows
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
    cfg = replace(select_mxfp4_w4a16_config("gfx1151", *shape, 40), lds_mode=f"xor_{operand}")
    assert cfg.validate(shape).lds_bytes == 2 * expected
    for side, rows in (("a", 192), ("b", 128)):
        layout = cfg.lds_rows(rows, side)
        if side == operand:
            assert layout == (rows, 64, 64)
        else:
            assert layout == ((2, 2, 2, rows // 8), (288, 144, 72, 576), 72)
    for override in ({"stage_k": 32}, {"lds_buffers": 2}, {"wmma_a_pipeline": True}):
        with pytest.raises(ValueError, match="XOR"):
            replace(cfg, **override).validate(shape)


@pytest.mark.parametrize(
    "shape,lds_mode",
    [((192, 14336, 5120), "xor_a"), ((384, 34816, 5120), "xor_b"),
     ((384, 5120, 6144), "swizzle"), ((192, 5120, 17408), "swizzle"),
     ((256, 5120, 6144), "xor_b"), ((1024, 5120, 17408), "xor_b")],
)
def test_selected_lds_layout(shape, lds_mode):
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40).lds_mode == lds_mode


def test_unknown_projection_uses_heuristic():
    shape = (83, 3072, 2048)
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40) == _heuristic_config(*shape, 40)


@pytest.mark.parametrize(
    "shape,tile_n,stage_k,groups_n,split",
    [((13, 7680, 6016), 32, 32, 4, 2), ((64, 34816, 5120), 64, 16, 1, 1),
     ((80, 16384, 5120), 32, 16, 1, 1)],
)
def test_shared_scale_table_requires_unrolling(shape, tile_n, stage_k, groups_n, split):
    config = Rdna3Mxfp4W4a16GeneralConfig(
        group_tile_n=tile_n, stage_k=stage_k, waves_per_group_n=1, wave_groups_n=groups_n,
        split_k=split, k_unroll=2, b_decode_mode="shared",
    )
    config.validate(shape)
    with pytest.raises(ValueError, match="shared B scale table"):
        replace(config, k_unroll=1).validate(shape)


def test_prepare_odd_n():
    packed = torch.tensor([[0x11] * 16, [0x22] * 16, [0x33] * 16], dtype=torch.uint8)
    scales = torch.tensor([[1], [2], [3]], dtype=torch.uint8)
    prepared = prepare_gemm_mxfp4_w4a16_weight(packed, scales)
    packed.zero_()
    scales.zero_()
    assert (prepared.n, prepared.k) == (3, 32)
    restored = PreparedMXFP4Weight.from_packed(prepared.packed, prepared.scales)
    assert (restored.n, restored.k) == (3, 32)
    assert restored.packed is prepared.packed
    assert restored.scales is prepared.scales
    assert prepared.packed.tolist() == [[[0x11] * 4, [0x22] * 4, [0x33] * 4]] * 4
    assert prepared.scales.tolist() == [[1, 2, 3]]


def test_prepare_split_nibbles():
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76] * 4], dtype=torch.uint8)
    prepared = prepare_gemm_mxfp4_w4a16_weight(
        packed, torch.tensor([[127]], dtype=torch.uint8)
    )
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
        (1, 5120, 1056), (3, 5152, 1056), (8, 5120, 1056),
        (3, 5120, 1024), (33, 5120, 1024), (257, 5120, 1024), (513, 10240, 1024),
        (47, 10240, 1024), (77, 5120, 1024), (95, 5120, 1024),
        (64, 34816, 1024), (67, 16384, 1024), (89, 14336, 1024), (99, 16384, 1024),
        (119, 5120, 1024), (127, 96, 5120),
        (151, 5120, 1024), (183, 5120, 1024), (297, 5120, 1024),
        (363, 5120, 1024), (627, 5120, 1024),
        (53, 96, 5120), (261, 96, 5120), (109, 5120, 1024), (211, 16384, 1024),
        (405, 5120, 1024), (1025, 10240, 1024),
        (105, 10240, 1024), (107, 15360, 1024), (233, 15360, 1024),
        (3, 33, 64), (29, 127, 256), (5, 1, 32)]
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
def test_one_prepared_weight_across_families():
    n, k = 5120, 6144
    a, prepared, reference = _inputs(144, n, k)
    assert prepared.packed.shape == (k // 8, n, 4)
    assert prepared.scales.shape == (k // 32, n)
    families = set()
    for m in (1, 16, 112, 144):
        families.add(type(select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)))
        actual = flydsl_gemm_mxfp4_w4a16(a[:m], prepared)
        torch.testing.assert_close(actual, reference[:m], rtol=0.016, atol=0.03125)
    assert families == {Rdna3Mxfp4W4a16Dot2Config, Rdna3Mxfp4W4a16GeneralConfig, Rdna3Mxfp4W4a16PipelineConfig}


@_GFX1151
@pytest.mark.parametrize(
    "shape",
    [(1, 96, 5120), (2, 96, 5120), (7, 96, 5120), (4, 5120, 4096), (8, 5120, 3456)],
)
def test_dot2_offset_views_and_graphs(shape):
    m, n, k = shape
    a, prepared, reference = _inputs(*shape)
    assert isinstance(select_mxfp4_w4a16_config("gfx1151", *shape, 40), Rdna3Mxfp4W4a16Dot2Config)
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
@pytest.mark.parametrize("shape", [(11, 137, 96), (17, 96, 5120), (48, 128, 3072)])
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
@pytest.mark.parametrize("k,lds_buffers", [(96, 1), (224, 2)])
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
@pytest.mark.parametrize(
    "k,config_cls,schedule",
    [
        (384, Rdna3Mxfp4W4a16GeneralConfig, {"stage_k": 64, "traversal_group_m": 3}),
        (384, Rdna3Mxfp4W4a16PipelineConfig, {"stage_k": 32, "b_decode_mode": "prefetch4"}),
        (416, Rdna3Mxfp4W4a16PipelineConfig, {"stage_k": 64, "traversal_group_m": 3, "b_decode_mode": "prefetch2"}),
    ],
)
@pytest.mark.parametrize("row_mode", (True, "tiles"))
def test_runtime_m_graph_replays(k, config_cls, schedule, row_mode):
    n = 95
    a, prepared, reference = _inputs(97, n, k)
    cfg = config_cls(
        group_tile_m=16, group_tile_n=32, waves_per_group_n=1,
        split_k=3, k_unroll=2, left_in_registers=False, **schedule,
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
        key = (a.device, (kernel_rows, n, k), cfg)
        handle = _launch_wmma._cf_by_specialization[key]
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
    "shape,config_cls,schedule",
    [
        *[
            (
                (173, 157, 608),
                Rdna3Mxfp4W4a16PipelineConfig,
                {
                    "stage_k": 64,
                    "group_tile_m": 128,
                    "group_tile_n": 128,
                    "waves_per_group_m": 2,
                    "waves_per_group_n": 4,
                    "left_in_registers": False,
                    "b_decode_mode": "prefetch2",
                    "lds_mode": lds_mode,
                },
            )
            for lds_mode in ("xor_a", "xor_b")
        ],
        ((37, 93, 288), Rdna3Mxfp4W4a16GeneralConfig, {"split_k": 4, "split_k_mode": "bypass"}),
        (
            (517, 127, 5120),
            Rdna3Mxfp4W4a16GeneralConfig,
            {
                "stage_k": 64,
                "split_k": 4,
                "wave_groups_n": 2,
                "split_k_mode": "bypass",
            },
        ),
        ((3, 127, 192), Rdna3Mxfp4W4a16GeneralConfig, {"b_decode_mode": "shared", "split_k_mode": "compact"}),
        (
            (5, 191, 320),
            Rdna3Mxfp4W4a16GeneralConfig,
            {
                "stage_k": 16,
                "group_tile_n": 64,
                "b_decode_mode": "shared",
                "split_k_mode": "compact",
            },
        ),
        ((1, 155, 224), Rdna3Mxfp4W4a16GeneralConfig, {"wave_groups_n": 2, "split_k_mode": "compact"}),
        (
            (4, 67, 288),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_n": 16, "wave_groups_n": 2, "split_k": 3, "split_k_mode": "compact",
             "left_in_registers": False, "right_in_registers": True},
        ),
        (
            (8, 111, 352),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_n": 16, "wave_groups_n": 4, "split_k": 5, "split_k_mode": "compact",
             "left_in_registers": False, "right_in_registers": True},
        ),
        (
            (7, 273, 320),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"wave_groups_n": 4, "b_decode_mode": "shared", "split_k_mode": "compact"},
        ),
        (
            (129, 77, 320),
            Rdna3Mxfp4W4a16GeneralConfig,
            {
                "group_tile_m": 64,
                "waves_per_group_n": 2,
                "split_k": 1,
                "left_in_registers": False,
                "split_m_tail": True,
            },
        ),
        ((5, 29, 288), Rdna3Mxfp4W4a16GeneralConfig, {"split_k": 9}),
        ((97, 155, 352), Rdna3Mxfp4W4a16GeneralConfig, {"fence_stage_loads": True}),
        ((97, 155, 352), Rdna3Mxfp4W4a16GeneralConfig, {"stage_k": 64, "fence_stage_loads": True}),
        ((65, 131, 160), Rdna3Mxfp4W4a16GeneralConfig, {"column_shift_per_row": 2, "traversal_group_m": 2}),
        ((95, 163, 192), Rdna3Mxfp4W4a16GeneralConfig, {"column_shift_per_row": 3, "fence_stage_loads": True, "split_k": 4}),
        (
            (97, 109, 288),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_m": 48, "group_tile_n": 96, "waves_per_group_n": 3,
             "left_in_registers": False, "split_k": 3, "fence_stage_loads": True},
        ),
        (
            (193, 147, 320),
            Rdna3Mxfp4W4a16PipelineConfig,
            {"group_tile_m": 96, "group_tile_n": 96, "waves_per_group_m": 3, "waves_per_group_n": 2,
             "left_in_registers": False, "b_decode_mode": "prefetch2",
             "traversal_group_m": 2, "lds_buffers": 2},
        ),
        (
            (83, 109, 160),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_m": 80, "group_tile_n": 80, "waves_per_group_n": 5,
             "left_in_registers": False, "lds_buffers": 2, "column_shift_per_row": 1},
        ),
        (
            (113, 139, 256),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_m": 112, "group_tile_n": 112, "waves_per_group_m": 7,
             "left_in_registers": False, "split_k": 3},
        ),
        (
            (121, 157, 320),
            Rdna3Mxfp4W4a16GeneralConfig,
            {"group_tile_m": 128, "group_tile_n": 64, "waves_per_group_m": 2,
             "b_decode_mode": "shared", "hoist_b_scale_guard": True, "fence_stage_loads": True},
        ),
        (
            (109, 151, 352),
            Rdna3Mxfp4W4a16PipelineConfig,
            {"group_tile_m": 112, "group_tile_n": 64, "waves_per_group_n": 2,
             "left_in_registers": False, "b_decode_mode": "prefetch4"},
        ),
        ((17, 67, 96), Rdna3Mxfp4W4a16PipelineConfig, {"b_decode_mode": "prefetch2"}),
        ((13, 273, 128), Rdna3Mxfp4W4a16PipelineConfig, {"b_decode_mode": "prefetch4", "lds_buffers": 2}),
        (
            (67, 155, 224),
            Rdna3Mxfp4W4a16PipelineConfig,
            {
                "group_tile_n": 128,
                "waves_per_group_n": 4,
                "b_decode_mode": "prefetch4",
            },
        ),
    ],
)
def test_wmma_schedule_graph_replays(shape, config_cls, schedule):
    a, prepared, reference = _inputs(*shape)
    config = config_cls(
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
@pytest.mark.parametrize("lds_mode", ("padding", "swizzle"))
@pytest.mark.parametrize("k", (128, 96))
def test_cooperative_lds_layouts(lds_mode, k):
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
        lds_mode=lds_mode,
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
def test_repacked_register_layouts(left_in_registers, right_in_registers):
    shape = (3, 33, 64)
    a, prepared, reference = _inputs(*shape)
    config = replace(
        select_mxfp4_w4a16_config("gfx1151", *shape, 40),
        left_in_registers=left_in_registers,
        right_in_registers=right_in_registers,
        lds_mode="swizzle",
    )
    actual = flydsl_gemm_mxfp4_w4a16(a, prepared, config=config)
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)


def test_selected_kernel_families():
    seen = set()
    for n, k in _QWEN_PROJECTIONS:
        for m in _ROWS:
            config = select_mxfp4_w4a16_config("gfx1151", m, n, k, 40)
            seen.add(type(config))
    assert seen == set(_WMMA_KERNELS) | {Rdna3Mxfp4W4a16Dot2Config}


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
