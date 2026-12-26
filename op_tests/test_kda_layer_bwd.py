# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA layer ops (``aiter.ops.flydsl.kda_layer_bwd``) vs fp32 torch.

The projection GEMMs take bf16 operands; their references are fp32 matmuls of
the same bf16 values (the gate's low-rank input in full fp32, which the
hi / lo split approximates to ~2^-16), then the element-wise gate math in fp32.
"""

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from aiter.jit.utils.chip_info import get_gfx_runtime

HAS_FLYDSL = importlib.util.find_spec("flydsl") is not None
pytestmark = pytest.mark.skipif(
    not (HAS_FLYDSL and torch.cuda.is_available() and get_gfx_runtime() == "gfx950"),
    reason="the FlyDSL KDA layer ops need flydsl and gfx950",
)
if HAS_FLYDSL:
    from aiter.ops.flydsl import kda_layer_bwd as ops

H, K, R, D = 4, 128, 128, 256
LOWER_BOUND = -5.0


def _randn(*shape, dtype=torch.float32, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=gen)


def _assert_close(got, ref, tol, what):
    assert got.dtype == torch.float32, what
    assert got.shape == ref.shape, what
    assert torch.isfinite(got).all(), f"{what}: non-finite values"
    err = (got - ref).abs().max().item()
    scale = max(ref.abs().max().item(), 1.0)
    assert err <= tol * scale, f"{what}: max abs err {err:.3g} > {tol} * {scale:.3g}"


def _gate_inputs(M):
    lr = _randn(M, R, seed=1)
    f_b = (_randn(H * K, R, seed=2) * R**-0.5).bfloat16()
    dt_bias = _randn(H * K, seed=3) * 0.5
    gen = torch.Generator(device="cuda").manual_seed(4)
    A_log = torch.log(torch.rand(H + 2, device="cuda", generator=gen) * 15 + 1)
    return lr, f_b, dt_bias, A_log


def _z_ref(lr, f_b, dt_bias):
    return (lr.float() @ f_b.float().t() + dt_bias).unflatten(-1, (H, K))


def _gate_ref(z, A_log, lower_bound):
    a = A_log[:H].exp().view(H, 1)
    if lower_bound is None:
        return (-a * F.softplus(z)).flatten(-2)
    return (lower_bound * torch.sigmoid(a * z)).flatten(-2)


def _gate_bwd_ref(z, A_log, dg, lower_bound):
    a = A_log[:H].exp().view(H, 1)
    dg = dg.view_as(z)
    if lower_bound is None:
        dz = -dg * a * torch.sigmoid(z)
        dterm = -dg * a * F.softplus(z)
    else:
        sg = torch.sigmoid(a * z)
        dz = dg * lower_bound * sg * (1 - sg) * a
        dterm = dz * z
    return dz.flatten(-2), dterm.flatten(-2)


@pytest.mark.parametrize("M", [1000, 2048])
@pytest.mark.parametrize("lower_bound", [None, LOWER_BOUND])
def test_kda_gate_proj(M, lower_bound):
    lr, f_b, dt_bias, A_log = _gate_inputs(M)
    got = ops.kda_gate_proj(lr, f_b, dt_bias, A_log, H, lower_bound)
    ref = _gate_ref(_z_ref(lr, f_b, dt_bias), A_log, lower_bound)
    _assert_close(got, ref, 1e-4, "kda_gate_proj")


@pytest.mark.parametrize("M", [1000, 2048])
@pytest.mark.parametrize("lower_bound", [None, LOWER_BOUND])
def test_kda_gate_proj_bwd(M, lower_bound):
    lr, f_b, dt_bias, A_log = _gate_inputs(M)
    dg = _randn(M, H * K, seed=5)
    dz, dterm = ops.kda_gate_proj_bwd(lr, f_b, dt_bias, A_log, H, dg, lower_bound)
    rdz, rdterm = _gate_bwd_ref(_z_ref(lr, f_b, dt_bias), A_log, dg, lower_bound)
    _assert_close(dz, rdz, 1e-4, "kda_gate_proj_bwd dz")
    _assert_close(dterm, rdterm, 1e-4, "kda_gate_proj_bwd dterm")


@pytest.mark.parametrize("M", [1000, 2048])
@pytest.mark.parametrize("with_aux", [False, True])
def test_sigmoid_gate_proj(M, with_aux):
    x = _randn(M, D, seed=6)
    g_proj = (_randn(H * K, D, seed=7) * D**-0.5).bfloat16()
    aux = _randn(M, H * K, seed=8) if with_aux else None
    got = ops.sigmoid_gate_proj(x, g_proj, aux)
    ref = torch.sigmoid(x.bfloat16().float() @ g_proj.float().t())
    if with_aux:
        ref = ref * aux
    _assert_close(got, ref, 1e-5, "sigmoid_gate_proj")


@pytest.mark.parametrize("M", [1000, 2048])
def test_proj_gemms(M):
    """fwd / dgrad / wgrad, including the torch fallback (wgrad's K = M = 1000
    is a K tail the GEMM rejects); ``out`` receives the result either way."""
    a = _randn(M, D, seed=9)
    w = _randn(H * K, D, dtype=torch.bfloat16, seed=10)
    a16 = a.bfloat16().float()
    got = ops.proj_gemm(a, w, "fwd")
    _assert_close(got, a16 @ w.float().t(), 1e-5, "proj_gemm fwd")
    g = _randn(M, H * K, seed=11)
    g16 = g.bfloat16().float()
    dx, dw = ops.gate_proj_bwd_gemms(g, a, w)
    _assert_close(dx, g16 @ w.float(), 1e-5, "dgrad")
    _assert_close(dw, g16.t() @ a16, 1e-5, "wgrad")
    out = torch.empty(H * K, D, device="cuda")
    assert ops.proj_gemm(g, a, "wgrad", out=out) is out
    assert torch.equal(out, dw)


@pytest.mark.parametrize("rows", [1, 1000])
@pytest.mark.parametrize("dim", [64, 128])
def test_l2norm_bwd(rows, dim):
    """vs autograd of ``F.normalize``; row 0 is below eps (the clamped branch)."""
    x = _randn(rows, dim, seed=12)
    x[0] = 1e-9
    dy = _randn(rows, dim, seed=13)
    xr = x.clone().requires_grad_(True)
    (ref,) = torch.autograd.grad(F.normalize(xr, dim=-1, eps=1e-6), xr, dy)
    got = ops.l2norm_bwd(x, dy)
    _assert_close(got[:1], ref[:1], 1e-5, "l2norm_bwd clamped row")
    if rows > 1:
        _assert_close(got[1:], ref[1:], 1e-5, "l2norm_bwd")


def test_epilogue_rejects_bad_group():
    with pytest.raises(ValueError):
        ops.create_proj_epilogue_kernel(ops.EPI_KDA_GATE, 512, 100)
