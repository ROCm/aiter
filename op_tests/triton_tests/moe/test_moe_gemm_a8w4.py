# adapted from triton_kernels package
# original code https://github.com/triton-lang/triton/blob/main/python/triton_kernels/tests/test_matmul.py

import os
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
from aiter.ops.triton.moe.reduce import EpCombineScatter

# target-specific utilities
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view, shuffle_scale_moe
from op_tests.triton_tests.moe.moe_test_utils import assert_close
from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp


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


def make_inputs(
    m,
    n,
    k,
    do_gather,
    do_scatter,
    has_y_gammas,
    preshuffled,
    n_expts_tot,
    n_expts_act,
    act_dtype_str,
    hbm_swizzling,
    device="cuda",
):
    """Kernel operands, routing, and the dequantized reference operands."""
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

    return (
        x_tri,
        w_tri,
        x_mx_scales_tri,
        w_scale_tri,
        x_static_scale,
        bias_tri,
        rdata,
        gindx,
        sindx,
        gammas,
        swizzle_mx_scale,
        x_ref,
        w_ref,
        bias_ref,
        act_mxfp8,
        maxtol,
        rmstol,
    )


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

    (
        x_tri,
        w_tri,
        x_mx_scales_tri,
        w_scale_tri,
        x_static_scale,
        bias_tri,
        rdata,
        gindx,
        sindx,
        gammas,
        swizzle_mx_scale,
        x_ref,
        w_ref,
        bias_ref,
        act_mxfp8,
        maxtol,
        rmstol,
    ) = make_inputs(
        m,
        n,
        k,
        do_gather,
        do_scatter,
        has_y_gammas,
        preshuffled,
        n_expts_tot,
        n_expts_act,
        act_dtype_str,
        hbm_swizzling,
        device,
    )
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


def _exact_values(shape, choices):
    """Values that keep every partial sum of the GEMM exact in float32."""
    values = torch.tensor(choices, device="cuda", dtype=torch.float32)
    return values[torch.randint(len(choices), shape, device="cuda")]


@pytest.mark.parametrize(
    "n, k, unpadded_n, unpadded_k, gate_up",
    [
        (6144, 3072, 5760, 2880, True),  # gpt-oss-120b TP1 gate-up
        (3072, 3072, 2880, 2880, False),  # TP1 down
        (1024, 3072, 720, 2880, True),  # TP8 gate-up
        (3072, 512, 2880, 360, False),  # TP8 down, K % 32 != 0
    ],
)
@pytest.mark.parametrize("m", [16, 300, 2080])  # block_m 16 and larger
def test_unpadded_widths(m, n, k, unpadded_n, unpadded_k, gate_up):
    """Padded layers with the model widths in unpadded_N and unpadded_K."""
    if get_arch() != "gfx950":
        pytest.skip("Only gfx950 skips the padding above block_m 16.")
    torch.manual_seed(0)
    n_expts, topk = 32, 4
    _, rdata, gindx, sindx = init_routing_data(m, n_expts, topk, gate_up, not gate_up)

    x = _exact_values((m if gate_up else m * topk, k), [-1, -0.5, 0, 0.25, 1])
    x[:, unpadded_k:] = 0
    w = _exact_values((n_expts, k, n), [-6, -2, -0.5, 0, 1, 4])
    bias = _exact_values((n_expts, n), [-4, -1, 0, 2])
    gammas = None if gate_up else _exact_values((m * topk,), [0.125, 0.25, 0.5])

    scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    w_q, w_scales = downcast_to_mxfp(w.bfloat16(), torch.uint8, axis=1)
    w_ref = upcast_from_mxfp(w_q, w_scales, torch.bfloat16, axis=1)
    w_scales, swizzle = shuffle_scale_moe(
        w_scales,
        arch="gfx950",
        preshuffle_factor=32,
        scale_kwidth=8,
        return_layout=True,
    )
    x_fp8 = downcast_to_static_fp8(x, scale)
    ref_args = (
        x[:, :unpadded_k].bfloat16(),
        w_ref[:, :unpadded_k, :unpadded_n],
        bias[:, :unpadded_n],
        rdata,
        gindx,
    )
    ref = moe_gemm_torch(*ref_args, sindx, gammas, gate_up).bfloat16()
    args = (x_fp8, w_q, None, w_scales, scale, None, bias, rdata, gindx, sindx)
    args += (gammas, swizzle, torch.bfloat16, gate_up)
    widths = {"unpadded_N": unpadded_n, "unpadded_K": unpadded_k}
    n_out = ref.shape[1]
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import allocate_output

    def allocate_initialized_output(*args, **kwargs):
        matmul_output, final_output = allocate_output(*args, **kwargs)
        matmul_output.fill_(1)
        return matmul_output, final_output

    with pytest.MonkeyPatch.context() as patch:
        if gate_up:
            patch.setattr(
                "aiter.ops.triton.moe.moe_op_gemm_a8w4.allocate_output",
                allocate_initialized_output,
            )
        y = moe_gemm_a8w4(*args, **widths)
    if gate_up:
        # SwiGLU rounds; the other stage is exact.
        torch.testing.assert_close(y[:, :n_out], ref, rtol=1 / 128, atol=1e-6)
        if rdata.block_m > 16:
            # The next GEMM reads these columns.
            assert y.shape[1] == n // 2
            assert torch.count_nonzero(y[:, n_out:]) == 0
    else:
        assert torch.equal(y[:, :n_out], ref)
        # EP delivery, with one window row for each sorted row.
        dst_row = torch.arange(m * topk, dtype=torch.int32, device="cuda")
        window = torch.zeros((m * topk, n), dtype=torch.bfloat16, device="cuda")
        moe_gemm_a8w4(*args, **widths, ep_scatter=EpCombineScatter(window, dst_row))
        rows = moe_gemm_torch(*ref_args, None, gammas).bfloat16()
        assert torch.equal(window[:, :n_out], rows)


@pytest.mark.parametrize("m", [300, 2080])  # block_m above 16
def test_unpadded_n_mx_out(m):
    """With out_mx_quant, unpadded_N changes no output above block_m 16."""
    if get_arch() != "gfx950":
        pytest.skip("Only gfx950 skips the padding above block_m 16.")
    # TP8 gate-up: N is padded from 720 to 1024.
    inputs = make_inputs(
        m, 1024, 3072, True, False, False, False, 32, 4, "float8_e4m3fn", True
    )
    x, w, x_scales, w_scales, x_static, bias, rdata, gindx = inputs[:8]
    sindx, gammas, swizzle = inputs[8:11]
    args = (x, w, x_scales, w_scales, x_static, None, bias, rdata, gindx, sindx)
    args += (gammas, swizzle, torch.bfloat16, True)
    y, y_scale = moe_gemm_a8w4(*args, out_mx_quant=True)
    got, got_scale = moe_gemm_a8w4(*args, out_mx_quant=True, unpadded_N=720)
    assert torch.equal(got.view(torch.uint8), y.view(torch.uint8))
    assert torch.equal(got_scale, y_scale)


def _skip_unless_supported(backend, preshuffled):
    if get_arch() not in ("gfx950", "gfx1250", "gfx1250-strict"):
        pytest.skip("Kernel not supported on this GPU.")
    if (backend == "gluon" or preshuffled) and get_arch() not in (
        "gfx1250",
        "gfx1250-strict",
    ):
        pytest.skip(f"Gluon backend and preshuffle require gfx1250, got {get_arch()}.")


def _run_ep_scatter(inputs, backend, preshuffled, ep_scatter):
    x, w, x_scales, w_scales, x_static, bias, rdata, gindx, sindx, gammas = inputs[:10]
    return moe_gemm_a8w4(
        x,
        w,
        x_scales,
        w_scales,
        x_static,
        None,
        bias,
        rdata,
        gindx,
        sindx,
        gammas,
        inputs[10],
        torch.bfloat16,
        False,
        preshuffled=preshuffled,
        backend=backend,
        ep_scatter=ep_scatter,
    )


def _ep_reference_rows(inputs):
    """The sorted, route-weighted rows before the reduce."""
    rdata, gindx, gammas = inputs[6], inputs[7], inputs[9]
    x_ref, w_ref, bias_ref = inputs[11:14]
    return moe_gemm_torch(x_ref, w_ref, bias_ref, rdata, gindx, None, gammas, False)


_EP_SENTINEL = 4096.0


@pytest.mark.parametrize(
    "m, n, k, act_dtype_str, n_expts_tot, n_expts_act, preshuffled",
    [
        (16, 1024, 1024, "mxfloat8_e4m3fn", 128, 4, True),  # decode
        (1024, 1024, 1024, "mxfloat8_e4m3fn", 128, 4, True),  # prefill
        # prefill, static scale
        (4096, 3072, 3072, "float8_e4m3fn", 128, 4, True),
        # partial M and N tiles
        (300, 704, 800, "mxfloat8_e4m3fn", 8, 2, False),
        # a decode shape with many experts and few rows for each expert
        (256, 7168, 768, "mxfloat8_e4m3fn", 384, 6, True),
        (64, 7168, 2048, "float8_e4m3fn", 384, 8, True),
        (64, 7168, 1024, "float8_e4m3fn", 384, 8, True),
    ],
)
@pytest.mark.parametrize("row_pad", [0, 64])
@pytest.mark.parametrize("backend", ["gluon", "triton"])
def test_ep_scatter(
    m,
    n,
    k,
    act_dtype_str,
    n_expts_tot,
    n_expts_act,
    preshuffled,
    row_pad,
    backend,
):
    """Fused and standalone EP delivery put each row at ``out[dst_row[m]]``."""
    if preshuffled and backend == "triton":
        preshuffled = False
    _skip_unless_supported(backend, preshuffled)
    inputs = make_inputs(
        m, n, k, True, True, True, preshuffled, n_expts_tot, n_expts_act,
        act_dtype_str, preshuffled,
    )  # fmt: skip
    maxtol, rmstol = inputs[15:17]
    ref_rows = _ep_reference_rows(inputs)
    rows = ref_rows.shape[0]
    # Each kept row has its own destination; every fifth row is not delivered,
    # and some destination rows get nothing.
    y_rows = rows + 37
    dst_row = torch.randperm(y_rows, device="cuda")[:rows].to(torch.int32)
    dst_row[::5] = -1
    keep = dst_row >= 0
    kept_dst = dst_row[keep].long()

    outs = {}
    for fused in (True, False):
        store = torch.full(
            (y_rows, n + row_pad), _EP_SENTINEL, dtype=torch.bfloat16, device="cuda"
        )
        out = store[:, :n]
        got = _run_ep_scatter(
            inputs,
            backend,
            preshuffled,
            EpCombineScatter(out=out, dst_row=dst_row, fused=fused),
        )
        assert got.data_ptr() == out.data_ptr() and got.shape == out.shape
        assert_close(ref_rows[keep], out[kept_dst], maxtol=maxtol, rmstol=rmstol)
        untouched = torch.ones(y_rows, dtype=torch.bool, device="cuda")
        untouched[kept_dst] = False
        assert bool((store[untouched] == _EP_SENTINEL).all())
        assert bool((store[:, n:] == _EP_SENTINEL).all())
        outs[fused] = store
    assert torch.equal(outs[True], outs[False])


@pytest.mark.parametrize(
    "m, n, k, n_expts_tot",
    [
        (1024, 4096, 4096, 96),
        (4096, 4096, 4096, 32),
        (1024, 7168, 2048, 96),
        (4096, 7168, 2048, 32),
        (1024, 7168, 1024, 96),
        (4096, 7168, 1024, 32),
    ],
)
def test_ep_scatter_prefill_shapes(m, n, k, n_expts_tot):
    """The fused EP scatter gives the right rows for the retuned prefill shapes."""
    _skip_unless_supported("gluon", True)
    inputs = make_inputs(
        m, n, k, True, True, True, True, n_expts_tot, 4, "mxfloat8_e4m3fn", True
    )
    maxtol, rmstol = inputs[15:17]
    ref_rows = _ep_reference_rows(inputs)
    rows = ref_rows.shape[0]
    dst_row = torch.randperm(rows, device="cuda").to(torch.int32)
    out = torch.zeros((rows, n), dtype=torch.bfloat16, device="cuda")
    _run_ep_scatter(
        inputs, "gluon", True, EpCombineScatter(out=out, dst_row=dst_row, fused=True)
    )
    assert_close(ref_rows, out[dst_row.long()], maxtol=maxtol, rmstol=rmstol)


@pytest.mark.skipif(
    "AITER_MOE_STRESS_ITERS" not in os.environ,
    reason="opt-in stress test: set AITER_MOE_STRESS_ITERS, e.g. to 2000000",
)
def test_ep_scatter_is_repeatable_under_load():
    """Replay one fused EP-scatter call; each output must equal the first bit for bit."""
    _skip_unless_supported("gluon", True)
    iters = int(os.environ["AITER_MOE_STRESS_ITERS"])
    # The TDM scatter from LDS gave a wrong row in about 1 of 250000 calls here.
    n = 4096
    inputs = make_inputs(
        512, n, 4096, True, True, True, True, 256, 8, "mxfloat8_e4m3fn", True
    )
    maxtol, rmstol = inputs[15:17]
    ref_rows = _ep_reference_rows(inputs)
    rows = ref_rows.shape[0]
    dst_row = torch.randperm(rows, device="cuda").to(torch.int32)
    out = torch.zeros((rows, n), dtype=torch.bfloat16, device="cuda")
    scatter = EpCombineScatter(out=out, dst_row=dst_row, fused=True)

    _run_ep_scatter(inputs, "gluon", True, scatter)
    assert_close(ref_rows, out[dst_row.long()], maxtol=maxtol, rmstol=rmstol)
    # Compare bits, so that equal NaNs are not a mismatch. Count on the GPU: a
    # host sync for each call removes the load that shows the fault.
    out_bits = out.view(torch.int16)
    first_bits = out_bits.clone()
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(iters):
        _run_ep_scatter(inputs, "gluon", True, scatter)
        bad += (out_bits != first_bits).any()
    assert bad.item() == 0, f"{bad.item()} of {iters} calls gave a different output"
