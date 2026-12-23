# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit and 1-GPU FP32-oracle tests for MegaMoeTP BigM v2 occupancy-2 GEMM engine."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("flydsl")

import flydsl.expr as fx

from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_gemm import (
    CTRL_CUR_STRIDE,
    DEFAULT_GRID_OCC2,
    MAX_LDS_OCC2,
    TILE_M,
    XCD_COUNT,
    BigMV2CtrlLayout,
    BigMV2LdsLayout,
    compile_bigm_v2_compute,
    default_d_windows,
    g1_col_slices,
    hq_tile_bytes,
    hss_tile_bytes,
    s8_row_stride,
)


def _has_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


@pytest.mark.skipif(not _has_gfx950(), reason="requires gfx950 GPU")
@pytest.mark.parametrize("fmt", ("bf16", "fp8", "int4"))
def test_bigm_wire_codecs_gpu(fmt):
    import flydsl.compiler as flyc
    from flydsl.expr import const_expr, gpu, range_constexpr

    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_wire import (
        decode_wire_blk,
        decode_wire_pair,
        encode_wire_blk,
        encode_wire_pair,
        wire_row_bytes,
    )
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import (
        V4F,
        bld,
        bst,
        i32,
        rsrc,
        wait_vm,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    d_win = 1536 if fmt == "int4" else 1280
    guard, sentinel = 16, 0xA5
    stride = wire_row_bytes(d_win, fmt) + 2 * guard
    payload_bytes = {
        "bf16": 2 * d_win,
        "fp8": d_win + d_win // 32,
        "int4": d_win // 2 + d_win // 16 + d_win // 512,
    }[fmt]
    device = torch.device("cuda", torch.cuda.current_device())
    col = torch.arange(d_win, device="cpu")
    group = col // 16
    # Vary lanes, scale groups and the INT4 block exponent with values that
    # round-trip exactly in all three formats.
    pattern = torch.ldexp(
        ((col + group) % 16 - 8).float(), group % 3 + 2 * (col // 512)
    )
    pattern[group % 2 != 0] *= -1
    expected = torch.stack((torch.zeros_like(pattern), pattern)).to(device)
    paired = torch.full((2, stride), sentinel, dtype=torch.uint8, device=device)
    blocked = torch.full_like(paired, sentinel)
    outputs = torch.full(
        (2, 2, *expected.shape), torch.nan, dtype=torch.float32, device=device
    )

    @flyc.kernel(name=f"test_bigm_wire_{fmt}", known_block_size=[64, 1, 1])
    def kernel(x: fx.Int64, pair: fx.Int64, block: fx.Int64, out: fx.Int64):
        lane = i32(gpu.thread_id("x"))
        row = i32(gpu.block_id("x"))
        row_off = row * i32(stride) + i32(guard)
        rx = rsrc(x, expected.nbytes)
        rout = rsrc(out, outputs.nbytes)

        def load(col, count):
            vals = []
            for i in range_constexpr(count // 4):
                vec = fx.Vector(bld(rx, (row * i32(d_win) + col) * i32(4), i * 16, V4F))
                vals += [fx.Float32(vec[j]) for j in range(4)]
            return vals

        def store(vals, col, count, variant, decoded):
            off = ((row + i32((2 * variant + decoded) * 2)) * i32(d_win) + col) * i32(4)
            for i in range_constexpr(count // 4):
                vec = fx.Vector.from_elements(vals[4 * i : 4 * i + 4], fx.Float32)
                bst(vec, rout, off, i * 16)

        for variant in range_constexpr(2):
            wire = rsrc(pair if variant == 0 else block, paired.nbytes)
            if const_expr(variant == 0):
                col_pair = lane * i32(16)
                vals = encode_wire_pair(
                    load(col_pair, 16),
                    lane,
                    wire,
                    row_off,
                    0,
                    d_win,
                    fmt,
                    0,
                    return_rt=True,
                )
                store(vals, col_pair, 16, variant, 0)
            for blk in range_constexpr(2 if variant == 0 else 0, 3):
                half = blk == 2 and d_win == 1280
                lane_c = lane & i32(31) if const_expr(half) else lane
                col_blk = i32(blk * 512) + lane_c * i32(8)
                vals = encode_wire_blk(
                    load(col_blk, 8),
                    lane,
                    wire,
                    row_off,
                    blk,
                    d_win,
                    fmt,
                    0,
                    half_256=half,
                    return_rt=True,
                )
                if not const_expr(half) or lane < i32(32):
                    store(vals, col_blk, 8, variant, 0)
            wait_vm(0)
            if const_expr(variant == 0):
                vals = decode_wire_pair(lane, wire, row_off, 0, d_win, fmt, 0)
                store(vals, col_pair, 16, variant, 1)
            for blk in range_constexpr(2 if variant == 0 else 0, 3):
                half = blk == 2 and d_win == 1280
                lane_c = lane & i32(31) if const_expr(half) else lane
                col_blk = i32(blk * 512) + lane_c * i32(8)
                vals = decode_wire_blk(
                    lane, wire, row_off, blk, d_win, fmt, 0, half_256=half
                )
                if not const_expr(half) or lane < i32(32):
                    store(vals, col_blk, 8, variant, 1)

    @flyc.jit
    def launch(
        x: fx.Int64, pair: fx.Int64, block: fx.Int64, out: fx.Int64, stream: fx.Stream
    ):
        kernel(x, pair, block, out).launch(
            grid=(2, 1, 1), block=(64, 1, 1), stream=stream
        )

    _run_compiled(
        launch,
        expected.data_ptr(),
        paired.data_ptr(),
        blocked.data_ptr(),
        outputs.data_ptr(),
        torch.cuda.current_stream(device),
    )
    torch.testing.assert_close(outputs, expected.expand_as(outputs), rtol=0, atol=0)
    assert torch.equal(paired, blocked), "paired and block wire bytes differ"
    assert (paired[:, :guard] == sentinel).all(), "wire write before the row"
    assert (
        paired[:, guard + payload_bytes :] == sentinel
    ).all(), "wire write past payload"


@pytest.mark.skipif(not _has_gfx950(), reason="requires gfx950 GPU")
def test_bigm_sort_exact_routes_gpu():
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_frontend import (
        SORT_BLOCK_M,
        max_sorted_tiles,
    )
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_sort import (
        bigm_sort_launch,
        bigm_sort_workspace_groups,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    device = torch.device("cuda", torch.cuda.current_device())
    experts, topk = 1025, 16
    # Batches immediately before and after the two route chunk transitions.
    sizes = (2048, 2112, 8192, 8256)
    capacity = sizes[-1]
    groups = bigm_sort_workspace_groups(capacity * topk)
    tiles = max_sorted_tiles(capacity, experts, topk)
    ids = torch.full((capacity, topk), -1, dtype=torch.int32, device=device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    scratch = torch.empty((groups, experts), dtype=torch.int32, device=device)
    totals = torch.empty(experts, dtype=torch.int32, device=device)
    sorted_ids = torch.empty(tiles * SORT_BLOCK_M, dtype=torch.int32, device=device)
    sorted_weights = torch.empty_like(sorted_ids, dtype=torch.float32)
    tile_ids = torch.empty(tiles, dtype=torch.int32, device=device)
    valid = torch.empty(2, dtype=torch.int32, device=device)
    ptrs = tuple(
        t.data_ptr()
        for t in (
            ids,
            weights,
            scratch,
            totals,
            sorted_ids,
            sorted_weights,
            tile_ids,
            valid,
        )
    )
    route_index = torch.arange(capacity * topk, device=device).view_as(ids)
    expert_index = torch.arange(experts, device=device)

    def check(tokens):
        input_ids = ids[:tokens].flatten()
        input_weights = weights[:tokens].flatten()
        routes = (input_ids >= 0) & (input_ids < experts)
        counts = torch.bincount(input_ids[routes].long(), minlength=experts)
        blocks = (counts + SORT_BLOCK_M - 1) // SORT_BLOCK_M
        expected_tiles = expert_index.repeat_interleave(blocks)
        padded = expected_tiles.numel() * SORT_BLOCK_M
        assert valid.tolist() == [padded, tokens]
        assert torch.equal(tile_ids[: expected_tiles.numel()].long(), expected_tiles)

        row_counts = blocks * SORT_BLOCK_M
        starts = row_counts.cumsum(0) - row_counts
        row = torch.arange(padded, device=device) - starts.repeat_interleave(row_counts)
        live = row < counts.repeat_interleave(row_counts)
        packed, result_weights = sorted_ids[:padded], sorted_weights[:padded]
        assert (packed[~live] == (tokens | (topk << 24))).all().item()
        assert (result_weights[~live] == 0).all().item()
        out_tokens = (packed[live] & 0xFFFFFF).long()
        out_slots = packed[live].long() >> 24
        assert (
            ((out_tokens < tokens) & (out_slots >= 0) & (out_slots < topk)).all().item()
        )
        flat = out_tokens * topk + out_slots
        assert torch.equal(flat.sort().values, routes.nonzero().flatten())
        assert torch.equal(
            expected_tiles.repeat_interleave(SORT_BLOCK_M)[live], input_ids[flat]
        )
        assert torch.equal(result_weights[live], input_weights[flat])

    def fill_routes(seed):
        ids.copy_((route_index + seed) % (experts - 2))
        ids[::17, :2] = experts - 1  # Repeated routes to the last expert.
        ids[1::17, 0] = -1
        ids[2::17, -1] = experts
        weights.copy_(((route_index + seed) % 97 + 1) / 128)

    stream = torch.cuda.current_stream(device)
    for tokens in sizes:
        launch, active_groups = bigm_sort_launch(tokens, experts, topk, device.index)
        fill_routes(0)
        _run_compiled(launch, *ptrs, tokens, active_groups, stream)
        check(tokens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_compiled(
                launch, *ptrs, tokens, active_groups, torch.cuda.current_stream(device)
            )
        ids.fill_(-1)
        graph.replay()
        check(tokens)
        fill_routes(1)
        graph.replay()
        check(tokens)


# ---- CPU geometry & layout unit tests ----


@pytest.mark.parametrize(
    "model_dim,expected",
    [
        (2560, (1536, 512, 512)),
        (3584, (2048, 1024, 512)),
        (4096, (2048, 1024, 1024)),
        (5120, (2560, 1536, 1024)),
        (6144, (3072, 2048, 1024)),
        (7168, (3584, 2560, 1024)),
        (8192, (4096, 3072, 1024)),
    ],
)
def test_default_d_windows(model_dim: int, expected: tuple[int, int, int]) -> None:
    wins = default_d_windows(model_dim)
    assert wins == expected
    assert sum(wins) == model_dim
    assert all(w > 0 and w % 256 == 0 for w in wins)


def test_default_d_windows_invalid() -> None:
    assert default_d_windows(512) == (512,)
    assert default_d_windows(1024) == (1024,)
    with pytest.raises(ValueError):
        default_d_windows(256)
    with pytest.raises(ValueError):
        default_d_windows(3000)


@pytest.mark.parametrize(
    "inter_dim,expected",
    [
        (128, ((0, 2),)),
        (256, ((0, 4),)),
        (384, ((0, 4), (256, 2))),
        (512, ((0, 4), (256, 4))),
        (640, ((0, 4), (256, 4), (512, 2))),
        (768, ((0, 4), (256, 4), (512, 4))),
        (1024, ((0, 4), (256, 4), (512, 4), (768, 4))),
    ],
)
def test_g1_col_slices(inter_dim: int, expected: tuple[tuple[int, int], ...]) -> None:
    slices = g1_col_slices(inter_dim)
    assert slices == expected
    assert sum(64 * nj for _, nj in slices) == inter_dim


def test_g1_col_slices_invalid() -> None:
    with pytest.raises(ValueError):
        g1_col_slices(0)
    with pytest.raises(ValueError):
        g1_col_slices(192)


@pytest.mark.parametrize(
    "model_dim,inter_dim",
    [
        (3584, 384),
        (5120, 640),
        (6144, 512),
        (6144, 768),
        (7168, 512),
        (5120, 1024),
    ],
)
@pytest.mark.parametrize("a_dtype", ("fp4", "fp8"))
@pytest.mark.parametrize("h_dtype", ("fp4", "fp8"))
def test_lds_layout_fits_occ2_and_disjoint(
    model_dim: int, inter_dim: int, a_dtype: str, h_dtype: str
) -> None:
    wins = default_d_windows(model_dim)
    lay = BigMV2LdsLayout(
        model_dim=model_dim,
        inter_dim=inter_dim,
        max_d_win=max(wins),
        a_dtype=a_dtype,
        h_dtype=h_dtype,
    )
    assert lay.total_bytes <= MAX_LDS_OCC2
    assert 2 * lay.x_panel_bytes <= lay.off_h
    assert 2 * lay.relay_slot_bytes <= lay.off_h
    if lay.h_xs_overlay:
        # G1 slices 0..last-1 write [off_h, off_xs), disjoint from XS; G2 reads all H
        # [off_h, off_s8), disjoint from S8; HSS sits above both XS and S8.
        assert lay.off_h + lay.h_bytes - TILE_M * 128 == lay.off_xs
        assert lay.off_h + lay.h_bytes == lay.off_s8
        assert lay.off_xs + lay.xs_bytes <= lay.off_hss
        assert lay.off_s8 + lay.max_s8_bytes <= lay.off_hss
        assert lay.off_hss + lay.hss_bytes <= lay.off_claim
    else:
        assert lay.off_h + lay.h_bytes <= lay.off_hss
        assert lay.off_hss + lay.hss_bytes <= lay.off_xs
        assert lay.off_xs + max(lay.xs_bytes, lay.max_s8_bytes) <= lay.off_claim
    assert lay.off_claim + 32 <= lay.off_args
    assert lay.off_args + 160 <= lay.total_bytes
    if h_dtype == "fp4" and inter_dim <= 768:
        assert lay.h_resident_lds
    if h_dtype == "fp8" and inter_dim <= 640:
        assert lay.h_resident_lds
    if h_dtype == "fp8" and inter_dim >= 768:
        assert not lay.h_resident_lds


@pytest.mark.parametrize("num_windows", (1, 2, 3, 4))
def test_ctrl_layout_sector_isolated(num_windows: int) -> None:
    cl = BigMV2CtrlLayout(num_windows=num_windows, max_tiles=4096)
    assert cl.p1_cur_base % CTRL_CUR_STRIDE == 0
    assert cl.hrdy_base % CTRL_CUR_STRIDE == 0
    prev_end = cl.p1_cur_base + XCD_COUNT * CTRL_CUR_STRIDE
    for w in range(1, num_windows):
        base = cl.g2_cur_base(w)
        assert base >= prev_end
        assert base % CTRL_CUR_STRIDE == 0
        prev_end = base + XCD_COUNT * CTRL_CUR_STRIDE
    assert cl.hrdy_base >= prev_end
    assert cl.total_words >= cl.hrdy_base + 4096


# ---- 1-GPU gfx950 FP32 oracle ----


def _dequant_mxfp4(q_fp4x2: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=q_fp4x2.device,
    )
    u = q_fp4x2.view(torch.uint8)
    vals = torch.stack(
        [lut[(u & 0xF).to(torch.int64)], lut[((u >> 4) & 0xF).to(torch.int64)]], dim=-1
    ).reshape(*q_fp4x2.shape[:-1], -1)
    e = scale_e8m0.view(torch.uint8).to(torch.int32)
    sc = (
        torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 127)
        .reshape(*vals.shape[:-1], -1, 1)
        .expand(*vals.shape[:-1], -1, 32)
        .reshape_as(vals)
    )
    return vals * sc


def _fp32_act(
    gate: torch.Tensor,
    up: torch.Tensor,
    act: str,
    swiglu_limit: float | None,
    situ_beta: float,
    situ_linear_beta: float,
) -> torch.Tensor:
    g, u = gate.float(), up.float()
    lim = 7.0 if (act == "swiglu" and swiglu_limit is None) else swiglu_limit
    if act in ("silu", "swiglu") and lim is not None and math.isfinite(float(lim)):
        g = g.clamp(max=float(lim))
        u = u.clamp(min=-float(lim), max=float(lim))
    if act == "silu":
        return torch.nn.functional.silu(g) * u
    if act == "swiglu":
        return g * torch.sigmoid(1.702 * g) * (u + 1.0)
    if act == "situv2":
        b1, b2 = float(situ_beta), float(situ_linear_beta)
        return (b1 * torch.tanh(g / b1) * torch.sigmoid(g)) * (b2 * torch.tanh(u / b2))
    raise ValueError(act)


@pytest.mark.skipif(not _has_gfx950(), reason="requires gfx950 GPU")
@pytest.mark.parametrize(
    "model_dim,inter_dim,experts,topk,a_dtype,h_dtype,act,swiglu_limit,situ,grid_sync,p_dtype",
    [
        (5120, 640, 32, 7, "fp8", "fp4", "silu", None, (1.0, 1.0), True, "fp8"),
        (5120, 640, 32, 7, "fp8", "fp8", "silu", None, (1.0, 1.0), False, "fp8"),
        (3584, 384, 64, 16, "fp8", "fp4", "situv2", 0.5, (4.0, 25.0), True, "fp8"),
        (3584, 384, 64, 16, "fp4", "fp4", "situv2", None, (4.0, 25.0), False, "fp8"),
        (6144, 768, 16, 5, "fp4", "fp4", "swiglu", 7.0, (1.0, 1.0), False, "fp8"),
        (6144, 512, 16, 8, "fp8", "fp4", "silu", None, (1.0, 1.0), False, "fp8"),
        (3584, 384, 32, 7, "fp8", "fp8", "silu", None, (1.0, 1.0), True, "bf16"),
    ],
)
def test_bigm_v2_compute_fp32_oracle_gpu(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    a_dtype: str,
    h_dtype: str,
    act: str,
    swiglu_limit: float | None,
    situ: tuple[float, float],
    grid_sync: bool,
    p_dtype: str,
) -> None:
    from flydsl.compiler.kernel_function import CompilationContext

    import aiter
    from aiter import dtypes
    from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
    from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled, _run_compiled
    from aiter.ops.shuffle import shuffle_weight
    from aiter.test_common import checkAllclose
    from aiter.utility import fp4_utils

    device = torch.device("cuda", 0)
    tokens = 256
    wins = default_d_windows(model_dim)
    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    gen = torch.Generator(device=device).manual_seed(42)

    w1_bf = torch.randn(
        (experts, 2 * inter_dim, model_dim),
        dtype=dtypes.bf16,
        device=device,
        generator=gen,
    ).mul_(model_dim**-0.25)
    w1_ref, w1s_ref = quant(w1_bf, quant_dtype=dtypes.fp4x2)
    w1s_ref = w1s_ref.view(experts * 2 * inter_dim, model_dim // 32)
    w2_bf = torch.randn(
        (experts, model_dim, inter_dim),
        dtype=dtypes.bf16,
        device=device,
        generator=gen,
    ).mul_(inter_dim**-0.25)
    w2_ref, w2s_ref = quant(w2_bf, quant_dtype=dtypes.fp4x2)
    w2s_ref = w2s_ref.view(experts * model_dim, inter_dim // 32)

    w1 = shuffle_weight(w1_ref, layout=(16, 16)).view(torch.uint8).contiguous()
    w1s = fp4_utils.e8m0_shuffle(w1s_ref).view(torch.uint8).contiguous()
    w2 = shuffle_weight(w2_ref, layout=(16, 16)).view(torch.uint8).contiguous()
    w2s = fp4_utils.e8m0_shuffle(w2s_ref).view(torch.uint8).contiguous()

    x_bf = torch.randn(
        (tokens, model_dim), dtype=torch.bfloat16, device=device, generator=gen
    )
    x_q, x_s = per_1x32_mx_quant(x_bf, quant_mode=a_dtype)
    x_q = x_q.view(torch.uint8).contiguous()
    x_s = x_s.view(torch.uint8).contiguous()

    scores = torch.randn((tokens, experts), device=device, generator=gen)
    topv, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_w = torch.softmax(topv, dim=-1).float().contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()

    # Sort routes into BM64 tiles
    flat_e = topk_ids.reshape(-1)
    flat_w = topk_w.reshape(-1)
    tok_i = (
        torch.arange(tokens, device=device, dtype=torch.int32)
        .unsqueeze(1)
        .expand(tokens, topk)
        .reshape(-1)
    )
    slot_i = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(tokens, topk)
        .reshape(-1)
    )
    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e[order]
    id_s = ((slot_i << 24) | tok_i)[order]
    w_s = flat_w[order]

    counts = torch.bincount(e_s, minlength=experts)
    starts = torch.cumsum(counts, dim=0) - counts
    tiles_per_e = (counts + TILE_M - 1) // TILE_M
    n_tiles = int(tiles_per_e.sum().item())
    tile_base = torch.cumsum(tiles_per_e, dim=0) - tiles_per_e
    sorted_eids = torch.repeat_interleave(
        torch.arange(experts, device=device, dtype=torch.int32), tiles_per_e
    )
    sorted_ids = torch.full(
        (n_tiles * TILE_M,), tokens, dtype=torch.int32, device=device
    )
    sorted_w = torch.zeros((n_tiles * TILE_M,), dtype=torch.float32, device=device)
    dst = tile_base[e_s] * TILE_M + (
        torch.arange(e_s.numel(), device=device) - starts[e_s]
    )
    sorted_ids[dst] = id_s
    sorted_w[dst] = w_s
    nvalid = torch.tensor(
        [n_tiles * TILE_M, tokens * topk], dtype=torch.int32, device=device
    )

    hq = torch.empty(
        (n_tiles, hq_tile_bytes(inter_dim, h_dtype)), dtype=torch.uint8, device=device
    )
    hss = torch.empty(
        (n_tiles, hss_tile_bytes(inter_dim)), dtype=torch.uint8, device=device
    )
    # Each real route must overwrite its NaN sentinel.
    if p_dtype == "bf16":
        p8_w = [
            torch.full(
                (tokens * topk, dw), float("nan"), dtype=torch.bfloat16, device=device
            )
            for dw in wins
        ]
        s8_w = []
    else:
        p8_w = [
            torch.full((tokens * topk, dw), 0x7F, dtype=torch.uint8, device=device)
            for dw in wins
        ]
        s8_w = [
            torch.full(
                (tokens * topk, s8_row_stride(dw)),
                0xFF,
                dtype=torch.uint8,
                device=device,
            )
            for dw in wins
        ]
    p8_ptrs = torch.tensor(
        [t.data_ptr() for t in p8_w], dtype=torch.int64, device=device
    )
    s8_ptrs = torch.tensor(
        [t.data_ptr() for t in s8_w] or [0] * len(wins),
        dtype=torch.int64,
        device=device,
    )

    launch, _, ctrl_lay = compile_bigm_v2_compute(
        model_dim=model_dim,
        inter_dim=inter_dim,
        topk=topk,
        windows=wins,
        a_dtype=a_dtype,
        h_dtype=h_dtype,
        p_dtype=p_dtype,
        act=act,
        swiglu_limit=swiglu_limit,
        situ_beta=situ[0],
        situ_linear_beta=situ[1],
        max_tiles=max(4096, n_tiles + 64),
        grid_sync_p1=grid_sync,
        dev=0,
    )
    ctrl = torch.zeros((ctrl_lay.total_words,), dtype=torch.int32, device=device)
    args = (
        x_q.data_ptr(),
        x_s.data_ptr(),
        w1.data_ptr(),
        w1s.data_ptr(),
        w2.data_ptr(),
        w2s.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_w.data_ptr(),
        sorted_eids.data_ptr(),
        nvalid.data_ptr(),
        hq.data_ptr(),
        hss.data_ptr(),
        p8_ptrs.data_ptr(),
        s8_ptrs.data_ptr(),
        ctrl.data_ptr(),
        tokens,
        torch.cuda.current_stream(device),
    )
    with CompilationContext.compile_hints({"waves_per_eu": 2}):
        _preload_compiled(launch, *args)
    _run_compiled(launch, *args)
    torch.cuda.synchronize()

    assert int(ctrl[ctrl_lay.err].item()) == 0
    assert int(ctrl[ctrl_lay.p1_wgs_done].item()) == DEFAULT_GRID_OCC2
    for w_i in range(len(wins)):
        assert int(ctrl[ctrl_lay.win_ready_base + w_i].item()) == n_tiles

    # Reconstruct token-summed output from windowed P8 + S8
    if p_dtype == "bf16":
        parts = [p.float().view(tokens, topk, dw) for p, dw in zip(p8_w, wins)]
    else:
        parts = []
        for p8, s8, dw in zip(p8_w, s8_w, wins):
            fp = p8.view(torch.float8_e4m3fn).float().view(tokens * topk, dw // 32, 32)
            e = s8[:, : dw // 32].view(torch.uint8).to(torch.int32)
            assert torch.isfinite(
                fp
            ).all(), f"unwritten route payload in {dw}-column window"
            assert (e != 0xFF).all(), f"unwritten route scale in {dw}-column window"
            sc = torch.ldexp(
                torch.ones_like(e, dtype=torch.float32), e - 127
            ).unsqueeze(-1)
            parts.append((fp * sc).reshape(tokens, topk, dw))
    actual = torch.cat(parts, dim=-1).sum(dim=1)
    assert torch.isfinite(actual).all()

    # Independent FP32 oracle
    x_f32 = x_bf.float()
    ref_flat = torch.zeros(
        (tokens * topk, model_dim), dtype=torch.float32, device=device
    )
    w1s_e = w1s_ref.view(experts, 2 * inter_dim, model_dim // 32)
    w2s_e = w2s_ref.view(experts, model_dim, inter_dim // 32)
    for e_i in range(experts):
        rows = (flat_e == e_i).nonzero(as_tuple=False).squeeze(-1)
        if rows.numel() == 0:
            continue
        w1_e = _dequant_mxfp4(w1_ref[e_i], w1s_e[e_i])
        w2_e = _dequant_mxfp4(w2_ref[e_i], w2s_e[e_i])
        gu = x_f32[tok_i[rows]] @ w1_e.T
        h = _fp32_act(
            gu[:, :inter_dim], gu[:, inter_dim:], act, swiglu_limit, situ[0], situ[1]
        )
        ref_flat[rows] = (h @ w2_e.T) * flat_w[rows].unsqueeze(-1)
    ref = ref_flat.view(tokens, topk, model_dim).sum(dim=1)

    rel_l2 = float(
        ((actual - ref).pow(2).sum() / ref.pow(2).sum().clamp_min(1e-12)).sqrt().item()
    )
    tol = (
        0.08
        if (a_dtype == "fp8" and h_dtype == "fp8")
        else (0.18 if a_dtype == "fp8" else 0.25)
    )
    assert rel_l2 <= tol, f"rel_l2={rel_l2:.4f} > tol={tol}"
    # Allow row-to-row variation in quantization error while detecting a missing
    # or badly corrupted row even in a batch with many correct rows.
    row_norm = ref.norm(dim=1).clamp_min(1e-6)
    worst_row = float(((actual - ref).norm(dim=1) / row_norm).max())
    assert worst_row <= 2 * tol, f"worst_row={worst_row:.4f} > {2 * tol}"
    row_rms = row_norm[:, None] / math.sqrt(model_dim)
    miss = checkAllclose(
        ref / row_rms,
        actual / row_rms,
        rtol=tol,
        atol=2 * tol,
        printLog=False,
    )
    assert miss <= 0.05, f"{miss:.2%} of elements outside FP32 oracle tolerance"
