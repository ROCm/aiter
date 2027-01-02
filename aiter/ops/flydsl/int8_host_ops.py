# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ops on the 4-wave INT8 GEMM's epilogues and the INT8 LayerNorm quantize, for a block's
projections chained in INT8: ``a6w6_host_ops`` for INT8.

Activations (A) are INT8 ``[rows, K]`` with one FP32 scale per row, as ``kernels.int8_rows``
makes them. Weights are INT8, symmetric per output feature, in ``shuffle_weight(layout=(16,
16))``. A projection's ``columns`` are FP32 ``[2 * out_features]``: the weight's scales, then
the bias. Every op runs on the current stream. Every INT8 operand is under 2 GiB: the
kernels address them by Int32 byte offsets.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.kernels_common import per_device_cache
from .kernels.tensor_shim import _run_compiled


def int8_host_ops_unsupported(*, in_features=None, norm_features=None):
    """Why these ops cannot run here, or None. ``in_features``: a projection's input width
    (``int8_host_linear``, ``int8_host_linear_to_a``); ``norm_features``: the width of the
    rows ``norm_quant`` normalizes or ``int8_host_linear_to_a`` stores. Callers fall back to
    the unfused ops on a reason."""
    from .gemm_a8w8_bpreshuffle_4wave import MAX_K, MIN_K
    from .kernels.gemm_a8w8_int8_4wave import BLOCK_K
    from .kernels.int8_rows import CHUNK

    if get_gfx_runtime() != "gfx950":
        return f"needs gfx950, got {get_gfx_runtime()}"
    # A persistent workgroup takes an even number of K tiles.
    step = 2 * BLOCK_K
    if in_features is not None and (
        not MIN_K <= in_features <= MAX_K or in_features % step
    ):
        return (
            f"in_features must be a multiple of {step} in [{MIN_K}, {MAX_K}], got "
            f"{in_features}"
        )
    if norm_features is not None and (norm_features <= 0 or norm_features % CHUNK):
        return (
            f"an INT8 row must be a positive multiple of {CHUNK} wide, got "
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
    from .kernels.gemm_a8w8_int8_4wave import compile_int8_gemm_4w

    return compile_int8_gemm_4w(
        K=in_features, num_cu=get_cu_num(), bias=True, **options
    )


def _operands(a, a_scale, weight, columns, rows, in_features):
    n = columns.numel() // 2
    if n <= 0 or n % 16:
        raise ValueError(f"out_features must be a positive multiple of 16, got {n}")
    if max(rows, n) * in_features >= 2**31:
        raise ValueError(
            f"INT8 operands of {rows} and {n} rows by {in_features} reach 2 GiB"
        )
    for name, tensor, dtype, numel in (
        ("a", a, torch.int8, rows * in_features),
        ("a_scale", a_scale, torch.float32, rows),
        ("weight", weight, torch.int8, n * in_features),
        ("columns", columns, torch.float32, 2 * n),
    ):
        _check(name, tensor, dtype, numel, a.device)
    return n


def int8_host_linear(
    a,
    a_scale,
    weight,
    columns,
    *,
    rows,
    in_features,
    residual=None,
    gate=None,
    gelu=False,
):
    """``a @ weight.T + bias``, then the tanh GELU with ``gelu``, ``[rows, out_features]``
    BF16. With ``residual`` (BF16 ``[rows, out_features]``): ``bf16(residual + gate *
    bf16(a @ weight.T + bias))`` in the epilogue, ``gate`` ``[out_features]`` or None for
    ones."""
    n = _operands(a, a_scale, weight, columns, rows, in_features)
    if residual is None and gate is not None:
        raise ValueError("gate needs a residual")
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=a.device)
    stream = fx.Stream(torch.cuda.current_stream())
    operands = (
        a.view(-1),
        weight.view(-1),
        out.view(-1),
        a_scale.view(-1),
        columns.view(-1),
    )
    if residual is None:
        _run_compiled(_gemm(in_features, gelu=gelu), *operands, rows, n, stream)
        return out
    _check("residual", residual, torch.bfloat16, rows * n, a.device)
    epilogue = {"residual": residual.data_ptr()}
    if gate is not None:
        _check("gate", gate, torch.float32, n, a.device)
        epilogue["gate"] = gate.data_ptr()
    gemm = _gemm(in_features, gelu=gelu, residual_gate=True, gate_ones=gate is None)
    _run_compiled(gemm, *operands, *gemm.slots(**epilogue), rows, n, stream)
    return out


def int8_host_linear_to_a(
    a, a_scale, weight, columns, *, rows, in_features, gelu=False
):
    """``int8_host_linear``'s result as the next INT8 GEMM's A, ``quantize_rows`` of it. A
    row's scale needs the whole row, which no wave of the GEMM holds, so unlike the MXFP6
    one this is two kernels."""
    return quantize_rows(
        int8_host_linear(
            a, a_scale, weight, columns, rows=rows, in_features=in_features, gelu=gelu
        )
    )


def _new_a(rows, width, device):
    return (
        torch.empty((rows, width), dtype=torch.int8, device=device),
        torch.empty(rows, dtype=torch.float32, device=device),
    )


def quantize_rows(x):
    """The INT8 A of the BF16 ``x``, by rows over its last dimension: ``(codes, scale)``,
    INT8 ``[rows, width]`` and FP32 ``[rows]``."""
    from .kernels.int8_rows import compile_quantize_rows_int8

    width = x.shape[-1]
    rows = x.numel() // width
    _check("x", x, torch.bfloat16, rows * width, x.device)
    codes, scale = _new_a(rows, width, x.device)
    _run_compiled(
        compile_quantize_rows_int8(width),
        x.data_ptr(),
        codes.data_ptr(),
        scale.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    return codes, scale


@per_device_cache
def _norm_quant(d, eps, add_one):
    from .kernels.norm_quant import compile_norm_quant

    return compile_norm_quant(d, eps, add_one=add_one, int8=True)


def norm_quant(x, mul, add, *, eps, add_one=False):
    """``quantize_rows`` of ``bf16(LayerNorm(x) * m + add)`` per row of the BF16 ``x`` (the
    LayerNorm without an affine, over the last dimension), ``m`` = ``mul``, or ``1 + mul``
    with ``add_one`` (AdaLN's ``1 + scale`` as Wan computes it), in one pass. ``mul`` and
    ``add``: FP32, one value per channel."""
    d = x.shape[-1]
    rows = x.numel() // d
    _check("x", x, torch.bfloat16, rows * d, x.device)
    _check("mul", mul, torch.float32, d, x.device)
    _check("add", add, torch.float32, d, x.device)
    codes, scale = _new_a(rows, d, x.device)
    _run_compiled(
        _norm_quant(d, float(eps), bool(add_one)),
        x.data_ptr(),
        mul.data_ptr(),
        add.data_ptr(),
        codes.data_ptr(),
        scale.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    return codes, scale
