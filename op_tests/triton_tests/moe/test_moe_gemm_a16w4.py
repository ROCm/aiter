# adapted from triton_kernels package
# original code https://github.com/triton-lang/triton/blob/main/python/triton_kernels/tests/test_matmul.py

import os
from dataclasses import dataclass, fields
from functools import lru_cache

import pytest
import torch

# matmul utilities
from aiter.ops.triton.moe.moe_op_gemm_a16w4 import (
    moe_gemm_a16w4,
    moe_gemm_torch,
)

# routing utilities
from aiter.ops.triton.moe.moe_routing.routing import routing

# numerics utilities
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

# target-specific utilities
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.shuffle import gfx942_tile_major_pack, shuffle_scale_moe
from aiter.ops.triton.utils.types import str_to_torch_dtype
from op_tests.triton_tests.moe.moe_test_utils import assert_close
from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp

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
    torch.manual_seed(0)
    in_m = m * (n_expts_act if gindx is None else 1)
    shape_x = (in_m, k)
    x = alloc_rand(shape_x, device=device, dtype=act_dtype)  # row-major
    w = alloc_rand((n_expts_tot, k, n), device=device, dtype=weight_dtype)  # row-major
    bias = alloc_rand((n_expts_tot, n), device=device, dtype=torch.float32)
    if has_y_gammas:
        gamma = 2 ** torch.randint(
            -5, 0, (m * n_expts_act,), device=device, dtype=torch.float32
        )
    else:
        gamma = None
    return x, w, bias, gamma


# ---------------
# unit tests
# ---------------


_TUNED_ARCH = "gfx942"


@dataclass
class Case:
    m: int
    n: int
    k: int
    n_expts_tot: int = 1
    n_expts_act: int = 1
    hbm_swizzling: bool = False


@pytest.mark.parametrize(
    ", ".join(f.name for f in fields(Case)),
    [
        tuple(getattr(case, f.name) for f in fields(Case))
        for case in [
            Case(4, 4, 8, 2, 1),
            Case(4, 4, 8, 8, 2),
            Case(4, 4, 8, 128, 4),
            Case(4, 32, 64, 128, 4),
            Case(4, 1024, 3072, 128, 4),
            Case(32, 6144, 3072, 128, 4),
            Case(16, 1024, 1024, 128, 4),
            Case(16, 128, 128, 2, 1),
            Case(16, 256, 256, 128, 4),
            Case(4096, 256, 256, 128, 4),
            Case(1024, 3072, 512, 128, 4),
            Case(4096, 3072, 3072, 128, 4),
            Case(8192, 3072, 3072, 128, 4),
            Case(300, 400, 800, 8, 4),
            Case(1000, 704, 800, 8, 2),
            Case(4097, 1024, 1024, 128, 4),
            # gfx942 tuned table: m=256 -> block_m=128, m=128 -> block_m=64
            Case(256, 1536, 5120, 2, 1),
            Case(128, 1536, 5120, 2, 1),
            # w2 rows: m=256 reaches bm128_n5120_k768, m=128 reaches bm64_n5120_k768
            Case(256, 5120, 768, 2, 1),
            Case(128, 5120, 768, 2, 1),
            # gfx942 tuned table, gpt-oss (vLLM pads 2880 -> 3072):
            # m=1 -> block_m=16, m=256 -> block_m=32
            Case(1, 6144, 3072, 32, 4),
            Case(1, 3072, 3072, 32, 4),
            Case(256, 6144, 3072, 32, 4),
            Case(256, 3072, 3072, 32, 4),
            Case(16, 32, 256, 2, 1, hbm_swizzling=True),
            Case(16, 256, 256, 8, 4, hbm_swizzling=True),
            Case(32, 6144, 3072, 128, 4, hbm_swizzling=True),
            Case(32, 6144, 3072, 8, 4, hbm_swizzling=True),
            Case(64, 512, 4096, 256, 6, hbm_swizzling=True),
            Case(16, 1024, 1024, 128, 4, hbm_swizzling=True),
            Case(16, 1024, 1024, 2, 1, hbm_swizzling=True),
            Case(16, 256, 256, 128, 4, hbm_swizzling=True),
            Case(1024, 3072, 512, 128, 4, hbm_swizzling=True),
            Case(4096, 256, 256, 128, 4, hbm_swizzling=True),
            Case(4097, 1024, 1024, 128, 4, hbm_swizzling=True),
            Case(8192, 3072, 3072, 128, 4, hbm_swizzling=True),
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
@pytest.mark.parametrize("backend", [None, "gluon", "triton"])
def test_op(
    m,
    n,
    k,
    do_gather,
    do_scatter,
    has_y_gammas,
    apply_swiglu,
    n_expts_tot,
    n_expts_act,
    hbm_swizzling,
    backend,
    device="cuda",
):

    if int(os.environ.get("AITER_IN_FFM_AM", "0")) == 1 and (
        m > 1024
        or n > 1024
        or k > 1024
        or n_expts_tot > 128
        or (m >= 1024 or n >= 1024 or k >= 1024 and n_expts_tot >= 128)
    ):
        pytest.skip("Test will take too long on FFM")

    if not (arch_info.is_fp4_avail() or arch_info.get_arch() == _TUNED_ARCH):
        pytest.skip("MXFP4 not supported on this architecture")

    if hbm_swizzling:
        if not arch_info.is_mx_scale_preshuffling_avail():
            pytest.skip(
                "Scale preshuffling on AMD GPU has not been emulated on non-CDNA4 arch yet."
            )
        if n % 32 != 0 or k % (32 * 8) != 0:
            pytest.skip(
                f"Shape {m}x{n}x{k} is not supported for scale swizzling on AMD GPU"
            )

    torch.manual_seed(0)

    weight_dtype_str = "mxfp4_e2m1"
    weight_dtype = str_to_torch_dtype[weight_dtype_str]

    m, rdata, gindx, sindx = init_routing_data(
        m, n_expts_tot, n_expts_act, do_gather, do_scatter, device=device
    )

    # x: (m, k)
    # w: (num_expts_tot, k, n)
    # bias: (num_expts_tot, n)
    # gammas: (m*num_expts_act)
    x_tri, w_tri, bias_tri, gammas = init_compute_data(
        m,
        n,
        k,
        gindx,
        sindx,
        n_expts_tot,
        n_expts_act,
        torch.bfloat16,
        torch.bfloat16,
        has_y_gammas,
        device=device,
    )
    x_ref, w_ref, bias_ref = x_tri.clone(), w_tri.clone(), bias_tri.clone()

    # downcast to mxfp
    w_tri, w_scale_tri = downcast_to_mxfp(w_tri, weight_dtype, axis=1)
    w_ref = upcast_from_mxfp(w_tri, w_scale_tri, torch.bfloat16, axis=1)
    if hbm_swizzling:
        w_scale_tri, swizzle_mx_scale = shuffle_scale_moe(
            w_scale_tri, preshuffle_factor=32, scale_kwidth=8, return_layout=True
        )
    else:
        swizzle_mx_scale = None

    x_mx_scales_tri = None
    out_dtype = torch.bfloat16
    x_static_scale = None
    quant_static_scale = None
    maxtol = 4e-1
    rmstol = 4e-2

    ref_y = moe_gemm_torch(
        x_ref, w_ref, bias_ref, rdata, gindx, sindx, gammas, apply_swiglu
    )

    tri_y = moe_gemm_a16w4(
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
        backend=backend,
    )
    assert_close(ref_y, tri_y, maxtol=maxtol, rmstol=rmstol)


def _assert_same_bits(a, b):
    """Same bf16 bits. +0 and -0 count as equal."""
    assert a.shape == b.shape, (a.shape, b.shape)
    a, b = a.contiguous(), b.contiguous()
    bad = (a.view(torch.int16) != b.view(torch.int16)) & ~((a == 0) & (b == 0))
    assert not bool(bad.any()), f"{int(bad.sum())} of {a.numel()} values differ"


_TILE_MAJOR_EXPERTS = 32


@lru_cache(maxsize=1)
def _dsv41_experts(tp):
    """Routed experts of one DeepSeek-V4.1 TP rank (hidden 5120, intermediate
    2304 / tp), 32 of them: vLLM's padded copy (intermediate rounded up to 256)
    and the unpadded tile-major copy, from the same random bytes."""
    e, hidden, inter = _TILE_MAJOR_EXPERTS, 5120, 2304 // tp
    np_ = -(-inter // 256) * 256
    dev, u8 = "cuda", torch.uint8
    gate_up = torch.randint(0, 256, (e, 2 * inter, hidden // 2), dtype=u8, device=dev)
    gate_up_s = torch.randint(
        117, 123, (e, 2 * inter, hidden // 32), dtype=u8, device=dev
    )
    down = torch.randint(0, 256, (e, hidden, inter // 2), dtype=u8, device=dev)
    down_s = torch.randint(119, 125, (e, hidden, inter // 32), dtype=u8, device=dev)
    w13 = torch.zeros((e, 2 * np_, hidden // 2), dtype=u8, device=dev)
    w13_s = torch.zeros((e, 2 * np_, hidden // 32), dtype=u8, device=dev)
    w2 = torch.zeros((e, hidden, np_ // 2), dtype=u8, device=dev)
    w2_s = torch.zeros((e, hidden, np_ // 32), dtype=u8, device=dev)
    w13[:, : 2 * inter], w13_s[:, : 2 * inter] = gate_up, gate_up_s
    w2[..., : inter // 2], w2_s[..., : inter // 32] = down, down_s
    padded = tuple(t.transpose(1, 2) for t in (w13, w13_s, w2, w2_s))
    tiled = (
        gfx942_tile_major_pack(gate_up, gate_up_s, scale_rounds=True),
        gfx942_tile_major_pack(down, down_s, scale_rounds=False),
    )
    plain = tuple(t.transpose(1, 2) for t in (gate_up, gate_up_s, down, down_s))
    return inter, padded, tiled, plain


# m -> routing block_m with 32 experts and top-6
_TILE_MAJOR_BLOCK_M = {1: 16, 128: 32, 256: 64, 1024: 128}


@pytest.mark.parametrize("m", list(_TILE_MAJOR_BLOCK_M))
@pytest.mark.parametrize("tp", [4, 8])
def test_op_gfx942_tile_major(tp, m):
    """w_layout="GFX942_TILE_MAJOR" reads the unpadded tile-major copy and gives
    the bits of the padded column-major copy, for w13 with SwiGLU and for w2
    with gammas and the top-k combine. The m values give routing blocks 16, 32,
    64 and 128. TP4 w2 rows end in a 32-byte K step, TP8 w2 rows in a 16-byte
    one. At m = 128 the result is also compared with the torch reference.
    SwiGLU runs without a clamp (limit=None): the clamp's inline-asm clip() is
    a separate issue and would make this a test of clip() instead of the layout."""
    if arch_info.get_arch() != _TUNED_ARCH:
        pytest.skip("the gfx942 tables give the padded and unpadded shapes one tile")
    torch.manual_seed(0)
    inter, padded, tiled, plain = _dsv41_experts(tp)
    w13, w13_s, w2, w2_s = padded
    (t13, t13_s, swz13), (t2, t2_s, swz2) = tiled
    logits = torch.randn((m, _TILE_MAJOR_EXPERTS), dtype=torch.float16, device="cuda")
    rdata, gindx, sindx = routing(logits, 6)
    assert rdata.block_m == _TILE_MAJOR_BLOCK_M[m], rdata.block_m
    x = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda")
    act = {
        "apply_swiglu": True,
        "alpha": 1.0,
        "limit": None,
        "swiglu_add_residual": False,
    }
    common = (None, None, None, rdata)

    h = moe_gemm_a16w4(x, w13, None, w13_s, *common, gather_indx=gindx, **act)
    h_t = moe_gemm_a16w4(
        x,
        t13,
        None,
        t13_s,
        *common,
        gather_indx=gindx,
        swizzle_mx_scale=swz13,
        w_layout="GFX942_TILE_MAJOR",
        **act,
    )
    assert not bool(h[:, inter:].any())
    _assert_same_bits(h_t, h[:, :inter])

    gammas = rdata.gate_scal
    y = moe_gemm_a16w4(h, w2, None, w2_s, *common, scatter_indx=sindx, gammas=gammas)
    y_t = moe_gemm_a16w4(
        h_t,
        t2,
        None,
        t2_s,
        *common,
        scatter_indx=sindx,
        gammas=gammas,
        swizzle_mx_scale=swz2,
        w_layout="GFX942_TILE_MAJOR",
    )
    assert bool(torch.isfinite(y).all())
    _assert_same_bits(y_t, y)

    if m == 128:
        p13, p13_s, p2, p2_s = plain
        r13 = upcast_from_mxfp(p13, p13_s, torch.bfloat16, axis=1)
        r2 = upcast_from_mxfp(p2, p2_s, torch.bfloat16, axis=1)
        h_ref = moe_gemm_torch(
            x, r13, None, rdata, gindx, None, None, True, 1.0, None, False
        )
        assert_close(h_ref, h_t, maxtol=4e-1, rmstol=4e-2)
        y_ref = moe_gemm_torch(h_t, r2, None, rdata, None, sindx, gammas)
        assert_close(y_ref, y_t, maxtol=4e-1, rmstol=4e-2)


def _ep_setup(
    m, n, k, n_expts_tot, n_expts_act, ep_size, ep_rank, do_gather, do_scatter
):
    device = "cuda"
    torch.manual_seed(0)
    weight_dtype = str_to_torch_dtype["mxfp4_e2m1"]
    m, rdata, gindx, sindx = init_routing_data(
        m, n_expts_tot, n_expts_act, do_gather, do_scatter, device=device
    )
    x, w, bias, _ = init_compute_data(
        m,
        n,
        k,
        gindx,
        sindx,
        n_expts_tot,
        n_expts_act,
        torch.bfloat16,
        torch.bfloat16,
        False,
        device=device,
    )
    w_tri, w_scale_tri = downcast_to_mxfp(w, weight_dtype, axis=1)
    n_local = n_expts_tot // ep_size
    lo, hi = ep_rank * n_local, (ep_rank + 1) * n_local
    expert_map = torch.full((n_expts_tot,), -1, dtype=torch.int32, device=device)
    expert_map[lo:hi] = torch.arange(n_local, dtype=torch.int32, device=device)
    gate_valid = (expert_map[rdata.topk_ids.long()] >= 0).to(torch.int32).contiguous()
    return (
        x,
        w_tri,
        w_scale_tri,
        bias,
        rdata,
        gindx,
        sindx,
        lo,
        hi,
        expert_map,
        gate_valid,
    )


@pytest.mark.parametrize(
    "m, n, k, n_expts_tot, n_expts_act",
    [
        (16, 256, 256, 8, 2),
        (64, 512, 512, 128, 4),
        (300, 400, 800, 8, 4),
        (1024, 512, 512, 128, 4),
    ],
)
@pytest.mark.parametrize("ep_size, ep_rank", [(4, 0), (4, 2)])
@pytest.mark.parametrize(
    "do_gather, do_scatter", [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("apply_swiglu", [False, True])
def test_op_expert_parallel(
    m,
    n,
    k,
    n_expts_tot,
    n_expts_act,
    ep_size,
    ep_rank,
    do_gather,
    do_scatter,
    apply_swiglu,
):
    """Rank-local weights + global routing reproduce the local experts' output;
    non-local gates contribute exactly 0 to the top-k combine."""
    if not arch_info.is_fp4_avail():
        pytest.skip("MXFP4 not supported on this architecture")

    x, w_tri, w_scale_tri, bias, rdata, gindx, sindx, lo, hi, expert_map, gate_valid = (
        _ep_setup(
            m, n, k, n_expts_tot, n_expts_act, ep_size, ep_rank, do_gather, do_scatter
        )
    )

    # Reference on all global experts with non-local weights/bias zeroed.
    w_ref = upcast_from_mxfp(w_tri, w_scale_tri, torch.bfloat16, axis=1)
    bias_ref = bias.clone()
    is_nonlocal = torch.ones(n_expts_tot, dtype=torch.bool, device=x.device)
    is_nonlocal[lo:hi] = False
    w_ref[is_nonlocal] = 0
    bias_ref[is_nonlocal] = 0
    ref_y = moe_gemm_torch(
        x.clone(), w_ref, bias_ref, rdata, gindx, sindx, None, apply_swiglu
    )

    tri_y = moe_gemm_a16w4(
        x,
        w_tri[lo:hi],
        None,
        w_scale_tri[lo:hi],
        None,
        None,
        bias[lo:hi],
        rdata,
        gindx,
        sindx,
        None,
        None,
        torch.bfloat16,
        apply_swiglu,
        backend="triton",
        expert_map=expert_map,
        gate_valid=gate_valid,
    )

    if not do_scatter:
        # Sorted output: only local experts' rows are written.
        offs = rdata.expt_data.token_offs_raw
        r0, r1 = int(offs[lo]), int(offs[hi])
        ref_y, tri_y = ref_y[r0:r1], tri_y[r0:r1]
    assert_close(ref_y, tri_y, maxtol=4e-1, rmstol=4e-2)
