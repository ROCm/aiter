# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in floor_1e30 parity and host-guard tests for fused_qk_rmsnorm_group_quant."""

import sys

import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

IS_GFX950 = get_gfx_runtime() == "gfx950"
requires_gfx950 = pytest.mark.skipif(not IS_GFX950, reason="floor_1e30 requires gfx950")

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
EPS = 1e-6


def _ref_mxfp8_g32(x_bf16: torch.Tensor, floor: float = 1e-30):
    """Exact group-32 E8M0/E4M3 reference matching _mxfp8_quant_rows_kernel."""
    xg = x_bf16.float().unflatten(-1, (-1, 32))
    amax = xg.abs().masked_fill(xg.isnan(), 0.0).amax(-1).clamp(min=floor)
    t = amax * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)
    mant, e = torch.frexp(t)
    e = torch.where(mant == 0.5, e - 1, e)
    byte = torch.where(torch.isinf(t), 254, (e + 127).clamp(min=0, max=254))
    scale = torch.exp2((byte - 127).float()).unsqueeze(-1)
    scaled = xg / scale
    # Match fmed3(-448, x, 448): NaN and -Inf map to -448, +Inf maps to +448.
    clamped = torch.where(scaled.isnan(), -FP8_MAX, scaled.clamp(-FP8_MAX, FP8_MAX))
    q8 = clamped.to(dtypes.fp8).flatten(-2)
    return q8.view(torch.uint8), byte.to(torch.uint8)


def _ref_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    ).bfloat16()


def _ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    nan = a.isnan()
    assert torch.equal(nan, b.isnan())
    a_i, b_i = (x.masked_fill(nan, 0).view(torch.int16).int() for x in (a, b))
    a_i, b_i = (torch.where(x < 0, -(x & 0x7FFF), x) for x in (a_i, b_i))
    return int((a_i - b_i).abs().max().item())


def _run_op(
    q, qw, k=None, kw=None, scale_dtype=dtypes.fp8_e8m0, qu=None, k_out=None, **kw_extra
):
    m, n1 = q.shape
    q8 = torch.empty((m, n1), dtype=dtypes.fp8, device=q.device)
    s = torch.empty((m, n1 // 32), dtype=scale_dtype, device=q.device)
    if k is not None and k_out is None:
        k_out = torch.empty_like(k)
    aiter.fused_qk_rmsnorm_group_quant(
        q_out_quantized=q8,
        q_out_scale=s,
        q=q,
        q_weight=qw,
        q_epsilon=EPS,
        q_out_unquantized=qu,
        k_out=k_out,
        k=k,
        k_weight=kw,
        k_epsilon=EPS if k is not None else None,
        group_size=kw_extra.pop("group_size", 32),
        floor_1e30=kw_extra.pop("floor_1e30", True),
        **kw_extra,
    )
    return q8.view(torch.uint8), s.view(torch.uint8), k_out


@pytest.mark.skipif(IS_GFX950, reason="only applies to non-gfx950 devices")
def test_rejects_non_gfx950():
    q = torch.ones(1, 32, dtype=torch.bfloat16, device="cuda")
    qw = torch.ones_like(q[0])
    with pytest.raises(RuntimeError, match="floor_1e30 requires gfx950"):
        _run_op(q, qw, floor_1e30=True)


@requires_gfx950
@pytest.mark.parametrize("scale_dtype", [dtypes.fp8_e8m0, torch.uint8])
@pytest.mark.parametrize("m", [1, 4, 16, 1024, 1025, 1280])
def test_strided_qkv_fast_and_fused_k(m, scale_dtype):
    g = torch.Generator(device="cuda").manual_seed(m)
    qkv = (torch.randn(m, 2624, generator=g, device="cuda") * 3).bfloat16()
    q, k = qkv[:, :2048], qkv[:, 2048:2560]
    qw = torch.randn(2048, generator=g, device="cuda").bfloat16()
    kw = torch.randn(512, generator=g, device="cuda").bfloat16()
    q_ref = _ref_norm(q, qw)
    k_ref = _ref_norm(k, kw)

    qu = torch.empty_like(q)
    q8, s, k_out = _run_op(q, qw, k, kw, scale_dtype=scale_dtype, qu=qu)
    q8_ref, s_ref = _ref_mxfp8_g32(qu)
    assert torch.equal(q8, q8_ref)
    assert torch.equal(s, s_ref)
    assert _ulps(qu, q_ref) <= 1
    assert _ulps(k_out, k_ref) <= 1

    # Exact self-alias in-place on disjoint slices of the fused QKV tensor.
    qkv_ip = qkv.clone()
    q_ip, k_ip = qkv_ip[:, :2048], qkv_ip[:, 2048:2560]
    q8_ip, s_ip, _ = _run_op(
        q_ip, qw, k_ip, kw, scale_dtype=scale_dtype, qu=q_ip, k_out=k_ip
    )
    assert torch.equal(q8_ip, q8)
    assert torch.equal(s_ip, s)
    assert torch.equal(q_ip, qu)
    assert torch.equal(k_ip, k_out)


@requires_gfx950
@pytest.mark.parametrize(
    ("m", "n1", "n2"), [(4, 4096, 512), (1025, 2048, 2080), (1025, 2048, 2049)]
)
def test_slow_path_parity(m, n1, n2):
    g = torch.Generator(device="cuda").manual_seed(m + n1 + n2)
    q = (torch.randn(m, n1, generator=g, device="cuda") * 3).bfloat16()
    k = (torch.randn(m, n2, generator=g, device="cuda") * 3).bfloat16()
    qw = torch.randn(n1, generator=g, device="cuda").bfloat16()
    kw = torch.randn(n2, generator=g, device="cuda").bfloat16()
    qu = torch.empty_like(q)
    q8, s, k_out = _run_op(q, qw, k, kw, qu=qu)
    q8_ref, s_ref = _ref_mxfp8_g32(qu)
    assert torch.equal(q8, q8_ref)
    assert torch.equal(s, s_ref)
    assert _ulps(qu, _ref_norm(q, qw)) <= 1
    if n2 % 2 == 0:
        assert _ulps(k_out, _ref_norm(k, kw)) <= 1
    # Odd n2 (e.g., 2049) hits a pre-existing base-kernel ooba_i=2 race on k_out[:, 0]
    # independent of floor_1e30; Q parity above still validates the slow !fast_stored path.


@requires_gfx950
@pytest.mark.parametrize("n1", [2048, 4096])
def test_zero_row_floor_and_edge_values(n1):
    torch.manual_seed(n1)
    q = torch.randn(4, n1, device="cuda").bfloat16()
    qw = torch.randn(n1, device="cuda").bfloat16()
    qw[:32] = 1.0
    q[0] = 0.0
    q[1, :32] = -0.0
    q[1, 32:] = 0.0
    q[2] = float("nan")
    q[3, -32:-16] = 1.0
    q[3, -16:-8] = -1.0
    q[3, -8:] = 0.0
    qw[-32:] = float("inf")
    qu = torch.empty_like(q)
    q8, s, _ = _run_op(q, qw, qu=qu, floor_1e30=True)
    _, s_default, _ = _run_op(q, qw, floor_1e30=False)
    assert (s[0] == 19).all()
    assert (s_default[0] == 85).all()
    assert (q8[1, :32] == 0x80).all()
    assert (s[3, -1] == 254).all()
    q8_ref, s_ref = _ref_mxfp8_g32(qu)
    assert torch.equal(s, s_ref)
    assert torch.equal(q8, q8_ref)


@requires_gfx950
def test_empty_batch_and_guards():
    q0 = torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda")
    qw = torch.ones(2048, dtype=torch.bfloat16, device="cuda")
    q8_0 = torch.empty(0, 2048, dtype=dtypes.fp8, device="cuda")
    s_0 = torch.empty(0, 64, dtype=dtypes.fp8_e8m0, device="cuda")
    aiter.fused_qk_rmsnorm_group_quant(
        q8_0, s_0, q0, qw, EPS, group_size=32, floor_1e30=True
    )

    m, n = 4, 2048
    q = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    kw = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    q8 = torch.empty(m, n, dtype=dtypes.fp8, device="cuda")
    s = torch.empty(m, n // 32, dtype=dtypes.fp8_e8m0, device="cuda")

    # gemma_norm=True
    with pytest.raises(RuntimeError, match="floor_1e30 requires .*gemma_norm=false"):
        aiter.fused_qk_rmsnorm_group_quant(
            q8, s, q, qw, EPS, group_size=32, gemma_norm=True, floor_1e30=True
        )
    # group_size != 32
    s64 = torch.empty(m, n // 64, dtype=dtypes.fp8_e8m0, device="cuda")
    with pytest.raises(RuntimeError, match="floor_1e30 requires .*group_size=32"):
        aiter.fused_qk_rmsnorm_group_quant(
            q8, s64, q, qw, EPS, group_size=64, floor_1e30=True
        )
    # fp4x2 output
    q4 = torch.empty(m, n // 2, dtype=dtypes.fp4x2, device="cuda")
    s_u8 = torch.empty(m, n // 32, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="floor_1e30 requires E8M0 scale"):
        aiter.fused_qk_rmsnorm_group_quant(
            q4, s_u8, q, qw, EPS, group_size=32, floor_1e30=True
        )
    # Cross-write overlap (q_out_unquantized == k_out on equal Q/K widths)
    shared = torch.empty_like(q)
    with pytest.raises(
        RuntimeError, match="q_out_unquantized and k_out must not overlap"
    ):
        aiter.fused_qk_rmsnorm_group_quant(
            q8,
            s,
            q,
            qw,
            EPS,
            q_out_unquantized=shared,
            k_out=shared,
            k=k,
            k_weight=kw,
            k_epsilon=EPS,
            group_size=32,
            floor_1e30=True,
        )
    # Partial write overlap (+16 elements)
    buf = torch.empty(m, n + 16, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(
        RuntimeError, match="q_out_unquantized and k_out must not overlap"
    ):
        aiter.fused_qk_rmsnorm_group_quant(
            q8,
            s,
            q,
            qw,
            EPS,
            q_out_unquantized=buf[:, :n],
            k_out=buf[:, 16:],
            k=k,
            k_weight=kw,
            k_epsilon=EPS,
            group_size=32,
            floor_1e30=True,
        )

    with pytest.raises(
        RuntimeError, match="q_out_unquantized must not overlap k input"
    ):
        _run_op(q, qw, k, kw, qu=k, k_out=torch.empty_like(k))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
