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
from aiter.ops.flydsl.gemm_mxfp4_w4a16_config import (
    B_LDS_MODES,
    _heuristic_config,
    _read_transfer_ranges,
    _read_tuned_configs,
    _transfer_config,
    select_mxfp4_w4a16_config,
    validate_config,
)

_GFX1151 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or get_gfx_runtime_for_device() != "gfx1151",
    reason="Requires gfx1151",
)

_QWEN_PROJECTIONS = (
    (34816, 5120),
    (5120, 17408),
    (16384, 5120),
    (96, 5120),
    (14336, 5120),
    (5120, 6144),
)
_TUNED_M = {2**power for power in range(14)}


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


def test_unknown_projection_uses_heuristic():
    shape = (83, 3072, 2048)
    assert select_mxfp4_w4a16_config("gfx1151", *shape, 40) == _heuristic_config(*shape, 40)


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
