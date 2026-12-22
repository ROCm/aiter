# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit and 1-GPU FP32-oracle tests for MegaMoeTP BigM v2 occupancy-2 GEMM engine."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("flydsl")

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
    if lim is not None and math.isfinite(float(lim)):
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
        (3584, 384, 64, 16, "fp8", "fp4", "situv2", None, (4.0, 25.0), True, "fp8"),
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
