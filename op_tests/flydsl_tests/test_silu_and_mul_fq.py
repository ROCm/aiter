from functools import partial

import pytest
import torch

from aiter import dtypes
from aiter.ops.flydsl.kernels.tensor_shim import ptr_arg
from aiter.ops.flydsl.moe_kernels import (
    _get_compiled_silu_fused,
    _run_compiled,
    flydsl_silu_and_mul_interleaved,
    flydsl_swiglu_and_mul_interleaved,
)
from aiter.ops.quant import per_1x32_f4_quant
from aiter.utility.fp4_utils import moe_mxfp4_sort


def _swiglu_ref(x: torch.Tensor, inter_dim: int) -> torch.Tensor:
    gate, up = x.float().split([inter_dim, inter_dim], dim=-1)
    gate = gate.clamp(max=7.0)
    up = up.clamp(min=-7.0, max=7.0)
    return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)


def _situv2_ref(
    x: torch.Tensor, inter_dim: int, beta: float, linear_beta: float
) -> torch.Tensor:
    gate, up = x.float().split([inter_dim, inter_dim], dim=-1)
    return (
        beta
        * torch.tanh(gate / beta)
        * torch.sigmoid(gate)
        * linear_beta
        * torch.tanh(up / linear_beta)
    )


# An f32 input holding the bf16 values must give the bf16 input's result.
_IN_DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32}


@pytest.mark.parametrize("in_dtype", ["bf16", "f32"])
@pytest.mark.parametrize("beta, linear_beta", [(1.0, 1.0), (4.0, 25.0)])
def test_flydsl_situv2_fused_uses_runtime_betas(
    beta: float, linear_beta: float, in_dtype: str
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    token_num, topk, inter_dim = 4, 2, 256
    rows = token_num * topk
    x = torch.randn(rows, inter_dim * 2, dtype=torch.bfloat16, device=device)
    out = torch.empty(rows, inter_dim, dtype=torch.bfloat16, device=device)
    row_ids = torch.arange(rows, dtype=torch.int32, device=device)
    sorted_ids = (row_ids // topk) | ((row_ids % topk) << 24)
    num_valid_ids = torch.tensor([rows], dtype=torch.int32, device=device)

    kernel = _get_compiled_silu_fused(
        inter_dim,
        topk,
        quant_mode="none",
        gui_layout=False,
        act="situv2",
        enable_bias=False,
        in_dtype=in_dtype,
    )
    # ptr_arg keeps only the address: hold the converted input until the launch.
    x_in = x.to(_IN_DTYPES[in_dtype])
    _run_compiled(
        kernel,
        (
            ptr_arg(x_in),
            ptr_arg(out.view(torch.uint8)),
            ptr_arg(torch.empty(0, dtype=torch.uint8, device=device)),
            ptr_arg(sorted_ids),
            ptr_arg(num_valid_ids),
            ptr_arg(sorted_ids),
            ptr_arg(torch.empty(0, dtype=torch.float32, device=device)),
            token_num,
            rows,
            beta,
            1.0 / beta,
            linear_beta,
            1.0 / linear_beta,
            float("inf"),
            torch.cuda.current_stream(),
        ),
    )

    torch.testing.assert_close(
        out.float(),
        _situv2_ref(x, inter_dim, beta, linear_beta),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("in_dtype", ["bf16", "f32"])
@pytest.mark.parametrize("token_num, topk, inter_dim", [(4, 2, 256)])
def test_flydsl_swiglu_fused_fp4_quant_matches_reference(
    token_num: int, topk: int, inter_dim: int, in_dtype: str
):
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("MXFP4 is not available in this torch build")

    torch.manual_seed(0)
    device = torch.device("cuda")
    rows = token_num * topk

    gate = torch.linspace(-8.0, 8.0, rows * inter_dim, device=device).reshape(
        rows, inter_dim
    )
    up = torch.linspace(-2.0, 2.0, rows * inter_dim, device=device).reshape(
        rows, inter_dim
    )
    x = torch.cat([gate, up], dim=-1).to(torch.bfloat16)

    token_ids = torch.arange(token_num, device=device).repeat_interleave(topk)
    slot_ids = torch.arange(topk, device=device).repeat(token_num)
    order = torch.tensor([3, 0, 7, 2, 5, 1, 6, 4], device=device)
    sorted_ids = ((slot_ids[order] << 24) | token_ids[order]).to(torch.int32)
    num_valid_ids = torch.tensor([rows], dtype=torch.int32, device=device)

    out = torch.empty(
        (token_num, topk, inter_dim // 2), dtype=dtypes.fp4x2, device=device
    )
    scale_cols = inter_dim // 32
    padded_rows = (sorted_ids.numel() + 255) // 256 * 256
    padded_cols = (scale_cols + 7) // 8 * 8
    out_scale_sorted = torch.empty(
        padded_rows * padded_cols, dtype=torch.uint8, device=device
    )

    kernel = _get_compiled_silu_fused(
        inter_dim,
        topk,
        quant_mode="fp4",
        gui_layout=False,
        act="swiglu",
        enable_bias=False,
        in_dtype=in_dtype,
    )
    # ptr_arg keeps only the address: hold the converted input until the launch.
    x_in = x.to(_IN_DTYPES[in_dtype])
    _run_compiled(
        kernel,
        (
            ptr_arg(x_in),
            ptr_arg(out.view(-1).view(torch.uint8)),
            ptr_arg(out_scale_sorted),
            ptr_arg(sorted_ids),
            ptr_arg(num_valid_ids),
            ptr_arg(sorted_ids),
            ptr_arg(torch.empty(0, dtype=torch.float32, device=device)),
            token_num,
            sorted_ids.numel(),
            1.0,
            1.0,
            1.0,
            1.0,
            7.0,
            torch.cuda.current_stream(),
        ),
    )

    ref_act = _swiglu_ref(x, inter_dim)
    ref_out, ref_scale = per_1x32_f4_quant(ref_act, quant_dtype=dtypes.fp4x2)
    ref_scale_sorted = moe_mxfp4_sort(
        ref_scale.view(token_num, topk, -1),
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token_num,
    )

    ref_out = ref_out.view(token_num, topk, -1)
    torch.testing.assert_close(out.view(torch.uint8), ref_out.view(torch.uint8))
    ref_scale_bytes = ref_scale_sorted.view(torch.uint8).view(-1)
    scale_positions = []
    n32_sort = scale_cols * 32
    for row in range(rows):
        for col in range(scale_cols):
            scale_positions.append(
                (row >> 5) * n32_sort
                + (col >> 3) * 256
                + (col & 3) * 64
                + (row & 15) * 4
                + ((col >> 2) & 1) * 2
                + ((row >> 4) & 1)
            )
    scale_positions = torch.tensor(scale_positions, dtype=torch.long, device=device)
    torch.testing.assert_close(
        out_scale_sorted[scale_positions],
        ref_scale_bytes[scale_positions],
    )


def _interleaved_act_ref(x: torch.Tensor, act: str) -> torch.Tensor:
    """FP64 activation of interleaved [gate_b0(16), up_b0(16), gate_b1(16), ...] rows."""
    gate, up = x.double().unflatten(-1, (-1, 2, 16)).unbind(-2)
    gate, up = gate.flatten(-2), up.flatten(-2)
    if act == "swiglu":
        gate, up = gate.clamp(max=7.0), up.clamp(-7.0, 7.0)
        return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    return gate * torch.sigmoid(gate) * up


def _run_interleaved(act, x, sorted_ids, num_valid_ids, token_num, topk):
    """The interleaved activation the CK-Tile split-K stage 1 runs on x."""
    out = torch.full(
        (x.shape[0], x.shape[1] // 2),
        float("nan"),
        dtype=torch.bfloat16,
        device=x.device,
    )
    if act == "swiglu":
        flydsl_swiglu_and_mul_interleaved(x, out)
    else:
        flydsl_silu_and_mul_interleaved(
            x, out, sorted_ids, num_valid_ids, token_num, topk
        )
    return out


def _bf16_ulps(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """|out - ref| in units of the BF16 spacing at |ref|."""
    exponent = torch.floor(torch.log2(ref.abs().clamp(min=2.0**-126)))
    return (out.double() - ref).abs() / torch.exp2(exponent - 7)


@pytest.mark.parametrize("act", ["silu", "swiglu"])
@pytest.mark.parametrize("inter_dim", [256, 1536, 3072])
def test_flydsl_interleaved_act_fp32_input(act: str, inter_dim: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    token_num, topk = 4, 2
    rows = token_num * topk
    # Values BF16 cannot hold, as in the split-K workspace's FP32 sums.
    x = torch.randn(rows, inter_dim * 2, dtype=torch.float32, device=device) * 3
    # Rows in a shuffled sorted order, then padding entries past num_valid_ids.
    order = torch.randperm(rows, device=device)
    sorted_ids = ((order // topk) | ((order % topk) << 24)).to(torch.int32)
    padding = torch.full((8,), token_num | (topk << 24), dtype=torch.int32)
    sorted_ids = torch.cat([sorted_ids, padding.to(device)])
    num_valid_ids = torch.tensor([rows], dtype=torch.int32, device=device)
    run = partial(
        _run_interleaved,
        act,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token_num,
        topk=topk,
    )

    new = run(x)
    cast = run(x.to(torch.bfloat16))  # the cast the FP32 input replaces
    ref = _interleaved_act_ref(x, act)
    err_new, err_cast = _bf16_ulps(new, ref), _bf16_ulps(cast, ref)
    # One rounding of the FP32 activation: 0.5 ulp, plus the FP32 math.
    assert err_new.max().item() <= 1.0, f"max {err_new.max().item():.3f} ulp"
    # Rounding the input to BF16 first adds error, so the FP32 path is closer.
    assert (
        err_new.mean() < 0.8 * err_cast.mean()
    ), f"mean {err_new.mean().item():.3f} vs {err_cast.mean().item():.3f} ulp"
    # An FP32 input holding BF16 values reproduces the BF16 input's bits.
    exact = run(x.to(torch.bfloat16).float())
    assert torch.equal(
        exact, cast
    ), f"max {_bf16_ulps(exact, cast.double()).max().item():.3f} ulp from bf16 input"
