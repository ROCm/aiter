# adapted from triton_kernels package
# original code https://github.com/triton-lang/triton/blob/main/python/triton_kernels/tests/test_matmul.py

from dataclasses import dataclass, fields

import pytest
import torch

from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

# matmul utilities
from aiter.ops.triton.moe.moe_op_gemm_a8w4 import (
    moe_gemm_a8w4,
    moe_gemm_torch,
)

# routing utilities
from aiter.ops.triton.moe.moe_routing.routing import routing

# numerics utilities
from aiter.ops.triton.moe.quant_moe import (
    downcast_to_mxfp,
    downcast_to_static_fp8,
)

# target-specific utilities
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view, shuffle_scale_moe
from op_tests.triton_tests.moe.moe_test_utils import assert_close
from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp

import triton
from aiter.ops.triton.moe.moe_routing.routing import (
    _compute_expt_data_internal,
    EpScatterGeometry,
    ep_sort_routing,
    ExptData,
    RoutingData,
)


def preshuffle_moe_weight(w: torch.Tensor) -> torch.Tensor:
    """``(E, K, N)`` -> the gfx1250 WMMA TDM view ``(E, K*16, N//16)``.

    ``moe_shuffle_weight`` takes the ``(E, N, K)`` MoE weight orientation and
    returns the shuffled buffer in that same shape; ``moe_weight_decode_view``
    then reinterprets it (zero-copy) as the flattened view the kernel loads.
    """
    return moe_weight_decode_view(moe_shuffle_weight(w.transpose(-1, -2)))


def preshuffle_moe_wscale(s: torch.Tensor) -> torch.Tensor:
    """``(E, K//32, N)`` B-scale -> gfx1250 n32k4 layout, same orientation back.

    ``moe_shuffle_scale`` is the n32k4 tile (preshuffle 32, scale kwidth 4) and
    takes the ``(E, N, K//32)`` orientation, so transpose in and back out. This
    is the kwidth-4 counterpart of ``shuffle_scale_moe(..., scale_kwidth=4)``
    and must stay in step with ``SCALE_KWIDTH`` in the gfx1250 gluon kernels.
    """
    return moe_shuffle_scale(s.transpose(-1, -2)).transpose(-1, -2)


# ---------------
# initialize data
# ---------------


def alloc_rand(shape, device, dtype):
    if dtype.itemsize == 1:
        tmp = 2 ** -(torch.randint(4, 8, shape, device=device, dtype=torch.bfloat16))
        return tmp
    return torch.randn(shape, device=device, dtype=dtype)


def alloc_rand_like(x):
    return alloc_rand(x.shape, x.device, x.dtype)


def init_routing_data(
    m, n_expts_tot, n_expts_act, do_gather, do_scatter, device="cuda"
):
    logits = torch.randn((m, n_expts_tot), dtype=torch.float16, device=device)
    routing_data, gather_idx, scatter_idx = routing(logits, n_expts_act)
    routing_data.gate_scal = None
    gather_idx = gather_idx if do_gather else None
    scatter_idx = scatter_idx if do_scatter else None
    # TODO: re-enable
    # if do_gather and do_scatter and n_expts_act == 1 and n_expt_shards == 1:
    #     scatter_idx = mask_indx(scatter_idx, n_expts_act)
    return m, routing_data, gather_idx, scatter_idx


def init_compute_data(
    m,
    n,
    k,
    gindx,
    sindx,
    n_expts_tot,
    n_expts_act,
    act_dtype,
    weight_dtype,
    has_y_gammas,
    device="cuda",
):
    in_m = m * (n_expts_act if gindx is None else 1)
    shape_x = (in_m, k)
    x = alloc_rand(shape_x, device=device, dtype=act_dtype)
    w = alloc_rand((n_expts_tot, k, n), device=device, dtype=weight_dtype)
    bias = alloc_rand((n_expts_tot, n), device=device, dtype=torch.float32)
    if has_y_gammas:
        gamma = 2 ** torch.randint(
            -5, 0, (m * n_expts_act,), device=device, dtype=torch.float32
        )
    else:
        gamma = None
    return x, w, bias, gamma


def dtype_str_to_torch(dtype_str: str) -> torch.dtype:
    return torch.uint8 if dtype_str == "float4_e2m1" else getattr(torch, dtype_str)


# ---------------
# unit tests
# ---------------


@dataclass
class Case:
    m: int
    n: int
    k: int
    act_dtype_str: str
    n_expts_tot: int = 1
    n_expts_act: int = 1
    hbm_swizzling: bool = False


@pytest.mark.parametrize(
    ", ".join(f.name for f in fields(Case)),
    [
        tuple(getattr(case, f.name) for f in fields(Case))
        for case in [
            Case(32, 6144, 3072, "float8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(8192, 3072, 3072, "float8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(4, 1024, 3072, "float8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(1024, 3072, 512, "float8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(4096, 3072, 3072, "float8_e4m3fn", 128, 4),
            Case(16, 1024, 1024, "mxfloat8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(4096, 1024, 1024, "mxfloat8_e4m3fn", 128, 4),
            Case(16, 256, 256, "mxfloat8_e4m3fn", 128, 4, hbm_swizzling=True),
            Case(4096, 256, 256, "mxfloat8_e4m3fn", 128, 4),
            Case(1000, 704, 800, "mxfloat8_e4m3fn", 8, 2),
            Case(300, 400, 800, "float8_e4m3fn", 8, 4),
            Case(300, 400, 800, "mxfloat8_e4m3fn", 8, 4),
            Case(16, 400, 500, "float8_e4m3fn", 32, 2),
            Case(32, 500, 600, "mxfloat8_e4m3fn", 64, 4),
            Case(16, 512, 512, "float8_e4m3fn", 32, 2),
            Case(16, 512, 512, "mxfloat8_e4m3fn", 32, 2, hbm_swizzling=True),
            Case(64, 4096, 4096, "mxfloat8_e4m3fn", 256, 6, hbm_swizzling=True),
            Case(64, 4096, 2048, "mxfloat8_e4m3fn", 256, 6, hbm_swizzling=True),
            Case(32, 6144, 7168, "mxfloat8_e4m3fn", 96, 6, hbm_swizzling=True),
            Case(128, 7168, 3072, "mxfloat8_e4m3fn", 96, 6, hbm_swizzling=True),
            Case(64, 1536, 7168, "mxfloat8_e4m3fn", 384, 6, hbm_swizzling=True),
            Case(256, 7168, 768, "mxfloat8_e4m3fn", 384, 6, hbm_swizzling=True),
        ]
    ],
)
@pytest.mark.parametrize(
    "do_gather, do_scatter",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
@pytest.mark.parametrize("has_y_gammas", [False, True])
@pytest.mark.parametrize("apply_swiglu", [False, True])
@pytest.mark.parametrize("fused_quant", [False, True])
@pytest.mark.parametrize("out_mx_quant", [False, True])
@pytest.mark.parametrize("preshuffled", [False, True])
@pytest.mark.parametrize("backend", ["gluon", "triton"])
def test_op(
    m,
    n,
    k,
    do_gather,
    do_scatter,
    has_y_gammas,
    apply_swiglu,
    fused_quant,
    out_mx_quant,
    preshuffled,
    backend,
    n_expts_tot,
    n_expts_act,
    act_dtype_str,
    hbm_swizzling,
    device="cuda",
):

    if get_arch() not in ("gfx950", "gfx1250", "gfx1250-strict"):
        pytest.skip("Kernel not supported on this GPU.")

    if backend == "gluon" and get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip(f"Gluon backend requires gfx1250, got {get_arch()}.")

    if preshuffled and get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Preshuffled weights are only supported on gfx1250.")

    if preshuffled and backend == "triton":
        pytest.skip("Preshuffled weights are decoded by the gluon kernel only.")

    if preshuffled and ((k // 2) % 32 != 0 or n % 16 != 0):
        pytest.skip(
            f"Preshuffle requires (k//2) divisible by 32 and N divisible by 16, "
            f"got k//2={k // 2}, N={n}."
        )

    if get_arch() in ("gfx1250", "gfx1250-strict") and backend == "gluon":
        # temporary
        if do_gather and m > 1024 and act_dtype_str == "mxfloat8_e4m3fn":
            pytest.skip("do_gather (TDM async_gather) is not supported on gfx1250.")
        if apply_swiglu and has_y_gammas:
            pytest.skip("Swiglu and gammas are not supported together on gfx1250.")

    n_out = n // (2 if apply_swiglu else 1)
    if out_mx_quant:
        if fused_quant:
            pytest.skip("out_mx_quant supersedes static output quant.")
        if do_scatter:
            pytest.skip("out_mx_quant requires GEMM1-style (no scatter).")
        if n_out % 32 != 0:
            pytest.skip(f"out_mx_quant requires N_out % 32 == 0, got {n_out}.")

    if hbm_swizzling:
        if get_arch() == "gfx950" and (n % 32 != 0 or k % (32 * 8) != 0):
            pytest.skip(
                f"Shape {m}x{n}x{k} is not supported for scale swizzling on gfx950."
            )
        # gfx1250 uses the n32k4 layout (scale kwidth 4), so K only needs
        # K//32 divisible by 4; gfx950 still needs 8.
        if get_arch() in ("gfx1250", "gfx1250-strict") and (
            n % 32 != 0 or k % (32 * 4) != 0
        ):
            pytest.skip(
                f"Shape {m}x{n}x{k} is not supported for scale swizzling on gfx1250."
            )

    torch.manual_seed(0)

    weight_dtype_str = "mxfloat4_e2m1"
    weight_mxfp = weight_dtype_str.startswith("mx")
    if weight_mxfp:
        weight_dtype_str = weight_dtype_str[2:]
    act_mxfp8 = act_dtype_str.startswith("mx")
    if act_mxfp8:
        act_dtype_str = act_dtype_str[2:]

    weight_dtype = dtype_str_to_torch(weight_dtype_str)
    act_dtype = dtype_str_to_torch(act_dtype_str)
    m, rdata, gindx, sindx = init_routing_data(
        m, n_expts_tot, n_expts_act, do_gather, do_scatter, device=device
    )
    x_tri, w_tri, bias_tri, gammas = init_compute_data(
        m,
        n,
        k,
        gindx,
        sindx,
        n_expts_tot,
        n_expts_act,
        torch.bfloat16 if act_mxfp8 else act_dtype,
        torch.bfloat16,
        has_y_gammas,
        device=device,
    )
    x_ref, w_ref, bias_ref = x_tri.clone(), w_tri.clone(), bias_tri.clone()

    # downcast to mxfp
    w_tri, w_scale_tri = downcast_to_mxfp(w_tri, weight_dtype, axis=1)
    w_ref = upcast_from_mxfp(w_tri, w_scale_tri, torch.bfloat16, axis=1)
    if preshuffled:
        w_tri = preshuffle_moe_weight(w_tri)
    if hbm_swizzling:
        if get_arch() in ("gfx1250", "gfx1250-strict"):
            swizzle_mx_scale = "GFX1250_SCALE"
            w_scale_tri = preshuffle_moe_wscale(w_scale_tri)
        else:
            assert get_arch() == "gfx950"
            w_scale_tri, swizzle_mx_scale = shuffle_scale_moe(
                w_scale_tri,
                arch="gfx950",
                preshuffle_factor=32,
                scale_kwidth=8,
                return_layout=True,
            )
    else:
        swizzle_mx_scale = None

    if act_mxfp8:
        x_tri, x_mx_scales_tri = downcast_to_mxfp(x_tri, act_dtype, axis=-1)
        x_ref = upcast_from_mxfp(x_tri, x_mx_scales_tri, torch.bfloat16, axis=-1)
        x_static_scale = None
        maxtol = None
        rmstol = None
    else:
        x_mx_scales_tri = None
        x_static_scale = x_tri.abs().max().float() / 448.0
        x_tri = downcast_to_static_fp8(x_tri, x_static_scale)
        maxtol = 4e-1
        rmstol = 4e-2

    ref_y = moe_gemm_torch(
        x_ref, w_ref, bias_ref, rdata, gindx, sindx, gammas, apply_swiglu
    )
    if not act_mxfp8 and fused_quant:
        quant_static_scale = ref_y.abs().max().float() / 448.0
        out_dtype = torch.float8_e4m3fn
    else:
        quant_static_scale = None
        out_dtype = torch.bfloat16
    if out_mx_quant:
        maxtol, rmstol = (1.5e-1, 3e-2) if act_mxfp8 else (4e-1, 4e-2)
    tri_y = moe_gemm_a8w4(
        x_tri,
        w_tri,
        x_mx_scales_tri,
        w_scale_tri,
        x_static_scale,
        quant_static_scale,
        bias_tri,
        rdata,
        gindx,
        sindx,
        gammas,
        swizzle_mx_scale,
        out_dtype,
        apply_swiglu,
        preshuffled=preshuffled,
        out_mx_quant=out_mx_quant,
        backend=backend,
    )
    if out_mx_quant:
        tri_y, tri_y_scale = tri_y
        m_out = ref_y.shape[0]
        assert tri_y.dtype == torch.float8_e4m3fn
        assert tri_y_scale.dtype == torch.uint8
        assert tri_y.shape == (m_out, n_out)
        assert tri_y_scale.shape == (m_out, n_out // 32)
        tri_y = upcast_from_mxfp(tri_y, tri_y_scale, torch.bfloat16, axis=-1)
    elif not act_mxfp8 and fused_quant:
        tri_y = (tri_y.float() * quant_static_scale).to(ref_y.dtype)
    assert_close(ref_y, tri_y, maxtol=maxtol, rmstol=rmstol)


# ---------------
# SwiGLU activation correctness at block_m 128: the shared Triton _swiglu used
# v_min_f32 inline asm that clobbered a register on gfx1250. The gluon-native
# _swiglu uses gl.minimum. These tests run GEMM1 only (where SwiGLU is applied)
# and compare against an fp32 torch reference with per-row cosine, following
# repro_row12_gemm1.py.
# ---------------

_SKIP_SWIGLU = pytest.mark.skipif(
    get_arch() != "gfx1250",
    reason="SwiGLU inline-asm regression is gfx1250-only",
)

E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    device="cuda",
)


def _upcast_e2m1(q, s):
    v = torch.stack((E2M1[(q & 0xF).long()], E2M1[(q >> 4).long()]), -1).flatten(-2)
    return v * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)


def _upcast_fp8(q, s):
    return q.float() * torch.exp2(s.view(torch.uint8).float() - 127.0).repeat_interleave(
        32, -1
    )[..., : q.shape[-1]]


def _ep_routing_a8w4(M, E, E_LOCAL, TOPK, block_m, device):
    g = torch.Generator(device=device).manual_seed(0)
    vals, ids = torch.topk(torch.randn(M, E, generator=g, device=device), TOPK, dim=-1)
    ids = ids.to(torch.int32).contiguous()
    wts = torch.softmax(vals, -1).contiguous()
    emap = torch.full((E + 1,), -1, dtype=torch.int32, device=device)
    emap[0:E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32, device=device)
    n_gates = M * TOPK
    bufs = _compute_expt_data_internal(E_LOCAL, n_gates, block_m, device)
    geo = EpScatterGeometry(
        src_token_map=torch.arange(M, dtype=torch.int32, device=device),
        max_tokens_per_rank=M, peer_rows=n_gates,
    )
    hist, gidx, sidx, gscal, gvalid, dst = ep_sort_routing(
        wts, ids, emap, E_LOCAL,
        torch.full((1,), M, dtype=torch.int32, device=device),
        M, TOPK, n_gates, bufs, ep_scatter_geometry=geo,
    )
    h = hist[:E_LOCAL]
    rd = RoutingData(block_m, gscal, h, E_LOCAL, TOPK, ExptData(h, bufs[0], bufs[1], bufs[2]))
    return rd, gidx, ids


def _gemm1_swiglu_a8w4_vs_torch_ref(M, E, E_LOCAL, TOPK, D, I, block_m, in_kernel_gather, device):
    """a8w4 GEMM1 with SwiGLU vs fp32 torch reference. 0 bad rows required."""
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(M, D, generator=g, device=device, dtype=torch.bfloat16)

    # weight: (E_LOCAL, K=D, N=2*I) -> MXFP4 kernel weight + fp32 ref
    g_w = torch.Generator(device=device).manual_seed(1)
    w = torch.randn(E_LOCAL, D, 2 * I, generator=g_w, device=device, dtype=torch.bfloat16) / D**0.5
    wq, ws = downcast_to_mxfp(w, torch.uint8, axis=1)
    w_ref = _upcast_e2m1(wq.transpose(1, 2), ws.transpose(1, 2)).transpose(1, 2)
    sk = moe_shuffle_scale(ws.transpose(-1, -2).contiguous()).transpose(-1, -2)
    wk = moe_weight_decode_view(moe_shuffle_weight(wq.transpose(-1, -2).contiguous()).contiguous())

    # routing
    rd, gidx, ids = _ep_routing_a8w4(M, E, E_LOCAL, TOPK, block_m, device)
    assert rd.block_m == block_m

    # quantize activation
    xq, xs = downcast_to_mxfp(x, torch.float8_e4m3fn, axis=-1)
    xr = _upcast_fp8(xq, xs)

    # fp32 torch reference: GEMM then SwiGLU then MX requant (GEMM1 only)
    n = int(rd.expt_data.hist.sum())
    gate = gidx.long()[:n]
    tok = gate // TOPK
    exp = ids.flatten().long()[gate]
    ref = torch.empty(n, I, device=device)
    for e in exp.unique().tolist():
        sel = (exp == e).nonzero(as_tuple=True)[0]
        h = xr[tok[sel]] @ w_ref[e]
        ref[sel] = h[:, ::2] * torch.sigmoid(h[:, ::2]) * h[:, 1::2]
    ref_rq = _upcast_fp8(*downcast_to_mxfp(ref.bfloat16(), torch.float8_e4m3fn, axis=-1))

    # kernel GEMM1
    if in_kernel_gather:
        y, ys = moe_gemm_a8w4(
            xq, wk, xs, sk, None, None, None, rd, gather_indx=gidx,
            swizzle_mx_scale="GFX1250_SCALE", preshuffled=True,
            out_mx_quant=True, apply_swiglu=True, alpha=1.0, limit=1e4,
            swiglu_add_residual=False,
        )
    else:
        y, ys = moe_gemm_a8w4(
            xq[tok], wk, xs[tok], sk, None, None, None, rd, gather_indx=None,
            swizzle_mx_scale="GFX1250_SCALE", preshuffled=True,
            out_mx_quant=True, apply_swiglu=True, alpha=1.0, limit=1e4,
            swiglu_add_residual=False,
        )

    got = _upcast_fp8(y[:n], ys[:n])
    rc = torch.nn.functional.cosine_similarity(got, ref_rq, dim=1)
    bad = ~(rc > 0.99)
    n_bad = int(bad.sum())
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref_rq.flatten(), dim=0,
    ).item()
    assert n_bad == 0 and cos > 0.999, (
        f"a8w4 GEMM1 SwiGLU {'in-kernel gather' if in_kernel_gather else 'pre-gathered'} "
        f"block_m={block_m}: cos={cos:.6f} bad_rows={n_bad}/{n}"
    )


@_SKIP_SWIGLU
@pytest.mark.parametrize("M", [4096, 8192])
@pytest.mark.parametrize("in_kernel_gather", [True, False], ids=["gather", "pregathered"])
def test_gluon_swiglu_a8w4_no_bad_rows(M, in_kernel_gather, device="cuda"):
    """a8w4 GEMM1 SwiGLU at block_m 128 must produce 0 bad rows vs fp32 torch reference.

    The shared Triton _swiglu used v_min_f32 inline asm that clobbered a
    register the allocator believed was live. This caused scratch spills and
    non-deterministic corruption of rows 0-31 on gfx1250. The gluon-native
    _swiglu uses gl.minimum and has zero spills.
    """
    E, E_LOCAL, TOPK, D, I = 256, 128, 8, 2304, 2304
    _gemm1_swiglu_a8w4_vs_torch_ref(M, E, E_LOCAL, TOPK, D, I, 128, in_kernel_gather, device)
