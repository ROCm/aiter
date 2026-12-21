# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ops on the A6W6 host GEMM's epilogues and the MXFP6 LayerNorm quantize, for a block's
projections chained in MXFP6: each takes the MXFP6 A its producer stored, so no projection
quantizes its own input.

Activations (A) are packed as ``quant_mxfp6_gemm`` packs them; weights are the rows of the
projection in the host's order (``w[host_weight_order(out_features)]``), packed the same
way. Vectors (bias, gate, the LayerNorm's multiplier and shift) are FP32. An A that an op
returns leaves its guard tiles and padding rows unset: an A6W6 GEMM reads neither into its
output. Every op runs on the current stream. Every MXFP6 buffer an op reads or returns is
at most 2 GiB, as ``mxfp6_gemm_pack_size`` refuses a larger one: the kernels address them
by Int32 byte offsets.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.kernels_common import per_device_cache
from .kernels.tensor_shim import _run_compiled


def a6w6_host_ops_unsupported(*, in_features=None, norm_features=None):
    """Why these ops cannot run here, or None. ``in_features``: a projection's input width
    (``a6w6_host_linear``, ``a6w6_host_linear_to_a``); ``norm_features``: the width of the
    rows ``norm_quant`` normalizes. Callers fall back to the unfused ops on a reason."""
    from .kernels.gemm_a6w6_4wave import BLOCK_K
    from .kernels.norm_quant import CHUNK

    if get_gfx_runtime() != "gfx950":
        return f"needs gfx950, got {get_gfx_runtime()}"
    if in_features is not None and (in_features <= 0 or in_features % BLOCK_K):
        return (
            f"in_features must be a positive multiple of {BLOCK_K}, got {in_features}"
        )
    if norm_features is not None and (norm_features <= 0 or norm_features % CHUNK):
        return (
            f"norm_quant's rows must be a positive multiple of {CHUNK} wide, got "
            f"{norm_features}"
        )
    return None


def _check(name, tensor, dtype, numel, device):
    if (
        tensor.dtype != dtype
        or tensor.numel() != numel
        or not tensor.is_contiguous()
        or tensor.device != device
    ):
        raise ValueError(
            f"{name} must be a contiguous {dtype} tensor of {numel} elements on {device}"
        )


def _gemm(in_features, **options):
    from .kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w

    return compile_a6w6_host_4w(
        K=in_features, num_cu=get_cu_num(), bias=True, **options
    )


def _operands(a, a_scale, weight, weight_scale, bias, rows, in_features):
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    n = bias.numel()
    a_sizes = mxfp6_gemm_pack_size(rows, in_features)
    w_sizes = mxfp6_gemm_pack_size(n, in_features)
    for name, tensor, dtype, numel in (
        ("a", a, torch.uint8, a_sizes[0]),
        ("a_scale", a_scale, torch.uint8, a_sizes[1]),
        ("weight", weight, torch.uint8, w_sizes[0]),
        ("weight_scale", weight_scale, torch.uint8, w_sizes[1]),
        ("bias", bias, torch.float32, n),
    ):
        _check(name, tensor, dtype, numel, a.device)
    return n


def a6w6_host_linear(
    a,
    a_scale,
    weight,
    weight_scale,
    bias,
    *,
    rows,
    in_features,
    residual=None,
    gate=None,
):
    """``a @ weight.T + bias``, ``[rows, out_features]`` BF16, ``out_features`` the bias'
    size. With ``residual`` (BF16 ``[rows, out_features]``): ``bf16(residual + gate *
    bf16(a @ weight.T + bias))`` in the epilogue, ``gate`` ``[out_features]`` or None for
    ones."""
    n = _operands(a, a_scale, weight, weight_scale, bias, rows, in_features)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=a.device)
    stream = fx.Stream(torch.cuda.current_stream())
    operands = (
        a.view(-1),
        weight.view(-1),
        out.view(-1),
        a_scale.view(-1),
        weight_scale.view(-1),
        bias,
        bias[:1],
        bias[:1],
    )
    if residual is None:
        if gate is not None:
            raise ValueError("gate needs a residual")
        _run_compiled(_gemm(in_features), *operands, rows, n, stream)
        return out
    _check("residual", residual, torch.bfloat16, rows * n, a.device)
    epilogue = {"residual": residual.data_ptr()}
    if gate is not None:
        _check("gate", gate, torch.float32, n, a.device)
        epilogue["gate"] = gate.data_ptr()
    gemm = _gemm(in_features, residual_gate=True, gate_ones=gate is None)
    _run_compiled(gemm, *operands, *gemm.slots(**epilogue), rows, n, stream)
    return out


def a6w6_host_linear_to_a(
    a, a_scale, weight, weight_scale, bias, *, rows, in_features, gelu=False
):
    """``a @ weight.T + bias``, then the tanh GELU with ``gelu``, stored only as the next
    A6W6 GEMM's A: ``(packed, scale)``, bit for bit ``quant_mxfp6_gemm`` of the BF16
    ``[rows, out_features]`` result."""
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    n = _operands(a, a_scale, weight, weight_scale, bias, rows, in_features)
    sizes = mxfp6_gemm_pack_size(rows, n)
    packed = torch.empty(sizes[0], dtype=torch.uint8, device=a.device)
    scale = torch.empty(sizes[1], dtype=torch.uint8, device=a.device)
    gemm = _gemm(in_features, out_a=True, gelu=gelu, out_c=False)
    _run_compiled(
        gemm,
        a.view(-1),
        weight.view(-1),
        bias[:1],
        a_scale.view(-1),
        weight_scale.view(-1),
        bias,
        bias[:1],
        bias[:1],
        *gemm.slots(a_packed=packed.data_ptr(), a_scales=scale.data_ptr()),
        rows,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return packed, scale


@per_device_cache
def _norm_quant(d, eps, add_one):
    from .kernels.norm_quant import compile_norm_quant

    return compile_norm_quant(d, eps, add_one=add_one)


def norm_quant(x, mul, add, *, eps, add_one=False):
    """The MXFP6 A, ``(packed, scale)`` as ``quant_mxfp6_gemm`` packs it, of ``bf16(
    LayerNorm(x) * m + add)`` per row of the BF16 ``x`` (the LayerNorm without an affine,
    over the last dimension), ``m`` = ``mul``, or ``1 + mul`` with ``add_one`` (AdaLN's
    ``1 + scale`` as Wan computes it). ``mul`` and ``add``: FP32, one value per channel.
    """
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    d = x.shape[-1]
    rows = x.numel() // d
    _check("x", x, torch.bfloat16, rows * d, x.device)
    _check("mul", mul, torch.float32, d, x.device)
    _check("add", add, torch.float32, d, x.device)
    sizes = mxfp6_gemm_pack_size(rows, d)
    packed = torch.empty(sizes[0], dtype=torch.uint8, device=x.device)
    scale = torch.empty(sizes[1], dtype=torch.uint8, device=x.device)
    _run_compiled(
        _norm_quant(d, float(eps), bool(add_one)),
        x.data_ptr(),
        mul.data_ptr(),
        add.data_ptr(),
        packed.data_ptr(),
        scale.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    return packed, scale
