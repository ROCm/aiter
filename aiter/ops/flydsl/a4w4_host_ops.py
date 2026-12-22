# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ops on the A4W4 host GEMM's epilogues and the MXFP4 LayerNorm quantize, for a block's
projections chained in MXFP4: each takes the MXFP4 A its producer stored, so no projection
quantizes its own input.

Activations (A) are MXFP4 codes and shuffled E8M0 scales as ``get_hip_quant(QuantType.
per_1x32)(x, shuffle=True)`` returns them (or their bytes): codes ``[rows, K / 2]``, scales
``[pad256(rows), pad8(K / 32)]``. Weights are the rows of the projection in the host's
order (``w[host_weight_order(out_features)]``), quantized the same way, the codes then
``shuffle_weight(layout=(16, 16))``. Vectors (bias, gate, the LayerNorm's multiplier and
shift) are FP32. An A that an op returns leaves its scales' padding unset: an A4W4 GEMM
reads none of it into its output. Every op runs on the current stream. The kernels address
every MXFP4 buffer by Int32 byte offsets, so each is at most 2 GiB.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.utility import dtypes

from .kernels.kernels_common import per_device_cache
from .kernels.tensor_shim import _run_compiled

_CODES = (dtypes.fp4x2, torch.uint8)
_SCALES = (dtypes.fp8_e8m0, torch.uint8)
_MAX_BYTES = 2**31


def mxfp4_sizes(rows, cols):
    """The bytes of an MXFP4 ``[rows, cols]`` A: its codes and its shuffled scales."""
    groups = cols // 32
    return rows * cols // 2, (rows + 255) // 256 * 256 * ((groups + 7) // 8 * 8)


def a4w4_host_ops_unsupported(*, in_features=None, norm_features=None, rows=None):
    """Why these ops cannot run here, or None. ``in_features``: a projection's input width
    (``a4w4_host_linear``, ``a4w4_host_linear_to_a``); ``norm_features``: the width of the
    rows ``norm_quant`` normalizes; ``rows``: the tokens. Callers fall back to the unfused
    ops on a reason."""
    from .kernels.gemm_a4w4_4wave_host import BLOCK_K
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
    for width in (in_features, norm_features):
        if (
            rows is not None
            and width is not None
            and max(mxfp4_sizes(rows, width)) > _MAX_BYTES
        ):
            return f"an MXFP4 [{rows}, {width}] A is past the 2 GiB its offsets reach"
    return None


def _check(name, tensor, allowed, numel, device):
    allowed = allowed if isinstance(allowed, tuple) else (allowed,)
    if (
        tensor.dtype not in allowed
        or tensor.numel() != numel
        or not tensor.is_contiguous()
        or tensor.device != device
    ):
        kinds = " or ".join(map(str, allowed))
        raise ValueError(
            f"{name} must be a contiguous {kinds} tensor of {numel} elements on {device}"
        )


def _bytes(t):
    # FlyDSL takes no FP4 or E8M0 tensors.
    return t.view(torch.uint8).view(-1)


def _gemm(in_features, **options):
    from .kernels.gemm_a4w4_4wave_host import compile_a4w4_host_4w

    return compile_a4w4_host_4w(
        K=in_features, num_cu=get_cu_num(), bias=True, **options
    )


def _operands(a, a_scale, weight, weight_scale, bias, rows, in_features):
    n = bias.numel()
    a_sizes = mxfp4_sizes(rows, in_features)
    w_sizes = mxfp4_sizes(n, in_features)
    for name, tensor, dtype, numel in (
        ("a", a, _CODES, a_sizes[0]),
        ("a_scale", a_scale, _SCALES, a_sizes[1]),
        ("weight", weight, _CODES, w_sizes[0]),
        ("weight_scale", weight_scale, _SCALES, w_sizes[1]),
        ("bias", bias, torch.float32, n),
    ):
        _check(name, tensor, dtype, numel, a.device)
    return n


def _empty_a(rows, cols, device):
    """An MXFP4 A as the quantize allocates it: codes and padded shuffled scales."""
    groups = cols // 32
    codes = torch.empty((rows, cols // 2), dtype=dtypes.fp4x2, device=device)
    scales = torch.empty(
        ((rows + 255) // 256 * 256, (groups + 7) // 8 * 8),
        dtype=dtypes.fp8_e8m0,
        device=device,
    )
    return codes, scales


def a4w4_host_linear(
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
        _bytes(a),
        _bytes(weight),
        out.view(-1),
        _bytes(a_scale),
        _bytes(weight_scale),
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


def a4w4_host_linear_to_a(
    a, a_scale, weight, weight_scale, bias, *, rows, in_features, gelu=False
):
    """``a @ weight.T + bias``, then the tanh GELU with ``gelu``, stored only as the next
    A4W4 GEMM's A: ``(codes, scales)``, bit for bit ``get_hip_quant(QuantType.per_1x32)(y,
    shuffle=True)`` of the BF16 ``[rows, out_features]`` result."""
    n = _operands(a, a_scale, weight, weight_scale, bias, rows, in_features)
    codes, scales = _empty_a(rows, n, a.device)
    gemm = _gemm(in_features, out_a=True, gelu=gelu, out_c=False)
    _run_compiled(
        gemm,
        _bytes(a),
        _bytes(weight),
        bias[:1],
        _bytes(a_scale),
        _bytes(weight_scale),
        bias,
        bias[:1],
        bias[:1],
        *gemm.slots(a_packed=codes.data_ptr(), a_scales=scales.data_ptr()),
        rows,
        n,
        fx.Stream(torch.cuda.current_stream()),
    )
    return codes, scales


@per_device_cache
def _norm_quant(d, eps, add_one):
    from .kernels.norm_quant import compile_norm_quant

    return compile_norm_quant(d, eps, add_one=add_one, mxfp4=True)


def norm_quant(x, mul, add, *, eps, add_one=False):
    """The MXFP4 A, ``(codes, scales)`` as ``get_hip_quant(QuantType.per_1x32)(y,
    shuffle=True)`` returns them, of ``y = bf16(LayerNorm(x) * m + add)`` per row of the
    BF16 ``x`` (the LayerNorm without an affine, over the last dimension), ``m`` = ``mul``,
    or ``1 + mul`` with ``add_one`` (AdaLN's ``1 + scale`` as Wan computes it). ``mul`` and
    ``add``: FP32, one value per channel."""
    d = x.shape[-1]
    rows = x.numel() // d
    _check("x", x, torch.bfloat16, rows * d, x.device)
    _check("mul", mul, torch.float32, d, x.device)
    _check("add", add, torch.float32, d, x.device)
    codes, scales = _empty_a(rows, d, x.device)
    _run_compiled(
        _norm_quant(d, float(eps), bool(add_one)),
        x.data_ptr(),
        mul.data_ptr(),
        add.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        rows,
        fx.Stream(torch.cuda.current_stream()),
    )
    return codes, scales
