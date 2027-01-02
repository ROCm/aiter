# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from ..utility.mx_types import MxScaleRoundMode

import torch
import torch.nn.functional as F
from torch import Tensor

from aiter.jit.utils.torch_guard import torch_compile_guard

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from ..plugin import route as _route
from ..utility import dtypes, fp4_utils
from ..utility import mx_types as _mx_types
from ..utility.mx_types import (
    MX_DEFAULT_ROUND_MODE,
    MxDtypeInt,
    MxScaleRoundModeInt,
)
from . import triton
from .enum import ActivationType, QuantType

# Type alias for round-mode parameters; Union keeps int interop without
# triggering the JIT build that loading MxScaleRoundMode would cause.
RoundModeLike = Union[int, "MxScaleRoundMode"]


def __getattr__(name):
    if name in ("MxScaleRoundMode", "MxFp4RoundMode"):
        cls = _mx_types.MxScaleRoundMode
        globals()["MxScaleRoundMode"] = cls
        globals()["MxFp4RoundMode"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Row lengths the HIP smooth quant kernel serves. Outside them it aborts the
# process (longer rows) or writes wrong values and past the end of the output
# (row length not a multiple of 4), so the interfaces refuse first.
_SMOOTHQUANT_MAX_COLS = 8192

# GPUs whose kernel converts to fp8: the ones with the fp8 conversion
# instruction (fp32_to_fp8_scaled_x2 in csrc/include/aiter_opus_plus.h). On any
# other GPU that conversion is a stub and the kernel writes zeros.
_SMOOTHQUANT_FP8_ARCHS = frozenset(
    ("gfx942", "gfx950", "gfx1200", "gfx1201", "gfx1250", "gfx1250-strict")
)


@functools.lru_cache(maxsize=1)
def _smoothquant_fp8_served() -> bool:
    """Whether the smoothquant interfaces take an fp8 ``out`` on this GPU: its
    kernel converts to fp8 and aiter has an fp8 dtype for it (where it has
    none, dtypes.fp8 is uint8, which the kernel takes for fp4)."""
    return dtypes.fp8 != torch.uint8 and get_gfx_runtime() in _SMOOTHQUANT_FP8_ARCHS


def _smoothquant_operands(
    name: str,
    out: Tensor,
    input: Tensor,
    x_scale: Tensor,
    y_scale: Tensor,
    topk_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Check the arguments of a smoothquant interface and return ``input`` as
    [tokens, n], the rows of ``out`` to write as [rows, n] (rows is tokens,
    times topk when ``topk_ids`` is given) and a dense ``x_scale``; None when
    there is no row to quantize. Like the CK kernels these interfaces
    replaced, ``input`` is taken as ``numel / n`` rows whatever its shape, and
    ``out`` and ``y_scale`` may be larger than what is written:
    smoothquant_fwd writes the first n elements of each row of ``out`` (its
    last dim, at least n wide), moe_smoothquant_fwd takes ``out`` as flat rows
    of n. The kernel walks ``x_scale`` and ``y_scale`` as dense memory and
    ``input`` as dense rows a multiple of n apart (fewer than 2^31 rows from
    the first to the last), so any other input or x_scale layout is copied
    and a strided y_scale is refused. It runs on the GPU of ``input`` and
    takes every argument as memory of that GPU, and with ``topk_ids`` it
    reads expert e's scales at ``e * n``: an argument on another device and
    an ``x_scale`` that is not [experts, n] (or [experts, 1, n]) are refused.
    It counts its rows in 32 bits: 2^31 rows or more are refused."""
    # The HIP kernel aborts the process on any other input / out dtype (or
    # takes a uint8 out for fp4), so refuse here.
    if input.dtype not in (dtypes.fp16, dtypes.bf16):
        raise RuntimeError(
            f"{name}: only fp16 and bf16 input is supported, got {input.dtype}"
        )
    # fp8 only where the kernel converts to it (see _smoothquant_fp8_served).
    if out.dtype != dtypes.i8 and not (
        out.dtype == dtypes.fp8 and _smoothquant_fp8_served()
    ):
        fp8 = f" and fp8 ({dtypes.fp8})" if _smoothquant_fp8_served() else ""
        raise RuntimeError(
            f"{name}: only int8{fp8} out is supported on {get_gfx_runtime()}, "
            f"got {out.dtype}"
        )
    # The kernel reads and writes these as fp32 / int32 whatever their dtype.
    for arg, t, dtype in (
        ("x_scale", x_scale, dtypes.fp32),
        ("y_scale", y_scale, dtypes.fp32),
        ("topk_ids", topk_ids, dtypes.i32),
    ):
        if t is not None and t.dtype != dtype:
            raise RuntimeError(f"{name}: {arg} must be {dtype}, got {t.dtype}")
    # The kernel gets every argument as a pointer on the GPU of input.
    device = input.get_device()
    if (
        device < 0
        or out.get_device() != device
        or x_scale.get_device() != device
        or y_scale.get_device() != device
        or (topk_ids is not None and topk_ids.get_device() != device)
    ):
        others = (
            ("out", out),
            ("x_scale", x_scale),
            ("y_scale", y_scale),
            ("topk_ids", topk_ids),
        )
        got = ", ".join(f"{arg} on {t.device}" for arg, t in others if t is not None)
        raise RuntimeError(
            f"{name}: input must be on a GPU and every other argument on the "
            f"same GPU, got input on {input.device}, {got}"
        )
    n = input.shape[-1]
    if n > _SMOOTHQUANT_MAX_COLS or n % 4 != 0:
        raise ValueError(
            f"{name}: unsupported row length {n}: the last dim of input must be "
            f"a multiple of 4 and at most {_SMOOTHQUANT_MAX_COLS}"
        )
    if input.numel() == 0:
        return None
    tokens = input.numel() // n
    rows = tokens
    if topk_ids is not None:
        if topk_ids.dim() != 2 or topk_ids.shape[0] != tokens:
            raise ValueError(
                f"{name}: topk_ids must be [{tokens}, topk], "
                f"got {tuple(topk_ids.shape)}"
            )
        rows = topk_ids.numel()
        if rows == 0:
            return None
    # The kernel counts its rows in 32 bits.
    if rows >= 2**31:
        raise ValueError(
            f"{name}: at most 2^31 - 1 rows are quantized in a call, got {rows}"
        )
    # Rows of out: flat rows of n for moe (and for a 1D out), else the first n
    # elements of each last-dim row. Their elements must be adjacent and the
    # rows at least n apart (the rows of an expanded out share their memory).
    out_rows = None
    if out.dim() == 2 and out.shape[1] == n:
        row_stride, stride = out.stride()
        if stride == 1 and (row_stride >= n or rows == 1):
            out_rows = out
    elif out.dim() > 0:
        width = n if topk_ids is not None or out.dim() < 2 else out.shape[-1]
        if width >= n and out.stride(-1) == 1:
            try:
                out_rows = out.view(-1, width)
            except RuntimeError:
                pass
            if out_rows is not None:
                if out_rows.stride(0) < n and rows > 1:
                    out_rows = None
                elif width != n:
                    out_rows = out_rows[:, :n]
    if out_rows is None or out_rows.shape[0] < rows:
        raise ValueError(
            f"{name}: out must hold {rows} rows of {n} elements, got shape "
            f"{tuple(out.shape)} with stride {tuple(out.stride())}"
        )
    if out_rows.shape[0] != rows:
        out_rows = out_rows[:rows]
    if y_scale.numel() < rows:
        raise ValueError(
            f"{name}: y_scale must hold {rows} elements, got {y_scale.numel()}"
        )
    if not y_scale.is_contiguous():
        raise ValueError(
            f"{name}: y_scale must be contiguous, got stride "
            f"{tuple(y_scale.stride())}"
        )
    if x_scale.numel() < n:
        raise ValueError(
            f"{name}: x_scale must hold {n} elements, got {x_scale.numel()}"
        )
    # Expert e's scales are read at e * n: the first dim of x_scale is the
    # experts, each with n adjacent elements.
    if topk_ids is not None and (
        x_scale.shape[-1] != n
        or x_scale.dim() != 2
        and (x_scale.dim() < 2 or x_scale.numel() != x_scale.shape[0] * n)
    ):
        raise ValueError(
            f"{name}: x_scale must be [experts, {n}] or [experts, 1, {n}], got "
            f"{tuple(x_scale.shape)}"
        )
    # The kernel takes dense rows a multiple of n apart and counts the rows
    # between them in 32 bits; anything else is copied.
    if not input.is_contiguous() and not (
        input.dim() == 2
        and input.stride(1) == 1
        and input.stride(0) % n == 0
        and input.stride(0) // n * tokens < 2**31
    ):
        input = input.contiguous()
    if input.dim() != 2:
        input = input.reshape(tokens, n)
    if not x_scale.is_contiguous():
        x_scale = x_scale.contiguous()
    return input, out_rows, x_scale


def _smoothquant_launch(out: Tensor, input: Tensor, *args) -> None:
    """Run the HIP kernel on the device of ``input``: the kernel is launched
    on the current stream of the current device, so that device is made
    current when it is not."""
    device = input.get_device()
    if device == torch.cuda.current_device():
        smooth_per_token_scaled_quant(out, input, *args)
    else:
        with torch.cuda.device(device):
            smooth_per_token_scaled_quant(out, input, *args)


def smoothquant_fwd(
    out: Tensor, input: Tensor, x_scale: Tensor, y_scale: Tensor
) -> None:
    """Per-token smooth quant of ``input`` ([m, n], fp16 / bf16) into ``out``:
    ``input * x_scale`` ([n], fp32) quantized with one fp32 scale per row,
    written to ``y_scale`` ([m]). ``out`` is int8 or fp8 and may have padded
    rows. Served by the HIP kernel of ``smooth_per_token_scaled_quant``, which
    takes fewer than 2^31 rows a call."""
    operands = _smoothquant_operands("smoothquant_fwd", out, input, x_scale, y_scale)
    if operands is None:
        return
    rows_in, rows_out, x_scale = operands
    _smoothquant_launch(rows_out, rows_in, y_scale, x_scale)


def moe_smoothquant_fwd(
    out: Tensor, input: Tensor, x_scale: Tensor, topk_ids: Tensor, y_scale: Tensor
) -> None:
    """Per-token smooth quant of ``input`` ([tokens, n], fp16 / bf16) once per
    expert slot: row ``k * tokens + t`` of ``out`` ([topk * tokens, n], int8 or
    fp8) is ``input[t] * x_scale[topk_ids[t, k]]`` quantized (``x_scale``
    [experts, n], fp32), with its fp32 scale in ``y_scale``. Served by the HIP
    kernel of ``smooth_per_token_scaled_quant``, which spreads the output rows
    over the GPU (fewer than 2^31 of them a call);
    ``moe_smooth_per_token_scaled_quant_v1`` writes the same bytes but walks
    the slots of a token one after the other.

    An id in ``topk_ids`` ([tokens, topk], int32) is a row of ``x_scale`` and
    must be below its row count; a negative id skips its output row and
    scale. The ids are not checked (that would wait for the GPU on every
    call): any other id makes the kernel read past ``x_scale``."""
    operands = _smoothquant_operands(
        "moe_smoothquant_fwd", out, input, x_scale, y_scale, topk_ids
    )
    if operands is None:
        return
    rows_in, rows_out, x_scale = operands
    tokens, n = rows_in.shape
    topk = topk_ids.shape[1]
    if not rows_out.is_contiguous():
        raise ValueError(
            f"moe_smoothquant_fwd: out must be contiguous, got stride "
            f"{tuple(out.stride())}"
        )
    # input as [tokens, topk, n] without a copy, out as the [tokens, topk, n]
    # view of its [topk, tokens, n] memory: the kernel then writes slot k of
    # token t, and its scale, at row k * tokens + t.
    _smoothquant_launch(
        rows_out.view(topk, tokens, n).transpose(0, 1),
        rows_in.unsqueeze(1).expand(-1, topk, -1),
        y_scale,
        x_scale,
        topk_ids.contiguous(),
    )


# following are pure torch implement
@functools.lru_cache
def get_dtype_max(dtype):
    try:
        dtypeMax = torch.finfo(dtype).max
    except TypeError:
        dtypeMax = torch.iinfo(dtype).max
    return dtypeMax


@_route(op="pertoken_quant", version=1)
def pertoken_quant(
    x,
    scale=None,
    x_scale=None,  # smooth_scale
    scale_dtype=dtypes.fp32,
    quant_dtype=dtypes.i8,
    dtypeMax=None,
):
    """Symmetric per-token quantization: one scale per row of ``x``.

    The reduction is over the LAST axis, so "token" means a row however many
    leading axes ``x`` has -- ``per_block_quant_wrapper`` relies on that,
    reshaping ``[m, n]`` to ``[-1, blk_n]`` and calling this to get
    ``per_1x128`` and friends out of the same body.

    Args:
        x: input of any shape; quantized along the last axis.
        scale: a precomputed per-token scale ``[..., 1]``. Given, it is used
            as-is and nothing is reduced -- a caller that already knows the
            scale (static quant, or a scale shared across a step) skips the
            amax pass. ``None`` derives it from ``x``.
        x_scale: optional smoothquant scale multiplied into ``x`` BEFORE the
            amax. Not the output scale, and not a second name for ``scale``.
        scale_dtype: dtype the returned scale is cast to.
        quant_dtype: output dtype; also fixes ``dtypeMax`` when that is None.
        dtypeMax: the magnitude ``quant_dtype`` is scaled to. Pass it to
            quantize against a bound other than the dtype's own maximum.

    Returns:
        ``(y, y_scale)`` -- a new ``quant_dtype`` tensor shaped like ``x``,
        and the ``scale_dtype`` scale of shape ``[..., 1]``. Nothing is
        written in place.

    A row whose amax is zero would give a zero scale and a division by it, so
    that scale is forced to 1: an all-zero row quantizes to zeros rather than
    to NaN.
    """
    x = x.to(dtypes.fp32)
    if x_scale is None:
        hidden_states = x
    else:
        # smooth quant
        hidden_states = x * x_scale

    if dtypeMax is None:
        dtypeMax = get_dtype_max(quant_dtype)

    per_token_scale = scale
    if scale is None:
        # [m, 1]
        per_token_amax, _ = torch.max(
            input=torch.abs(hidden_states), dim=-1, keepdim=True
        )
        per_token_scale = per_token_amax / dtypeMax
        per_token_scale[per_token_scale == 0] = 1

    # quant hidden_states
    y = (hidden_states / per_token_scale).to(dtype=quant_dtype)
    y_scale = per_token_scale.to(scale_dtype)
    return y, y_scale


def per_1x32_f4_quant(
    x,
    scale=None,
    quant_dtype=dtypes.fp4x2,
    shuffle=False,
    pack_dim=-1,
    round_mode: RoundModeLike = MX_DEFAULT_ROUND_MODE,
):
    """Torch reference for MXFP4 (E2M1) per-1x32 block-scale quantization.

    Mirrors the HIP path (:func:`per_1x32_f4_quant_hip` /
    :func:`quant_mxfp4_hip`) and the Triton path
    (:func:`per_1x32_f4_quant_triton`); all share the E8M0 block layout and
    the :class:`MxScaleRoundMode` enum. PyTorch equivalent:
    ``torchao/prototype/mx_formats/{config,mx_tensor}.py``.

    Args:
        x: Input of shape ``(..., N)`` or ``(M, N)``.
        scale: Pre-computed scale (optional, usually ``None``).
        quant_dtype: Must be ``dtypes.fp4x2``.
        shuffle: Apply e8m0 scale shuffling for hardware.
        pack_dim: ``-1`` (default) packs the last dim -> ``tl.dot_scaled``
            **LHS** ``A(M,K) -> fp4=(M,K//2), scale=(M,K//32)``;
            ``0`` packs the first dim -> **RHS**
            ``B(K,N) -> fp4=(K//2,N), scale=(K//32,N)``.
        round_mode: :class:`MxScaleRoundMode` or bare ``int`` 0..3
            (interchangeable). Default ``RoundUp`` (industry default:
            NV ROUND_UP / DSv4 Pro / FlashInfer / torchao RCEIL).
            See :class:`MxScaleRoundMode` for the four formulas and
            cross-stack mapping.

    Returns:
        ``(quantized_tensor, scale_tensor)``.
    """
    assert quant_dtype == dtypes.fp4x2

    # For large (>4 GiB) >=3D inputs, iterate the outermost dim so peak memory
    # scales with a single slice instead of the whole tensor. Quantization is
    # per-block along the last dim, so slicing leading dims is exact; ``shuffle``
    # is applied once on the assembled scale to preserve its cross-row layout.
    if x.dim() >= 3 and x.numel() * x.element_size() > 4 * 1024**3:
        assert pack_dim == -1, "pack_dim=0 requires a 2D input tensor (K, N)"
        parts = [
            per_1x32_f4_quant(
                x[i],
                scale=scale,
                quant_dtype=quant_dtype,
                shuffle=False,
                pack_dim=-1,
                round_mode=round_mode,
            )
            for i in range(x.shape[0])
        ]
        y = torch.stack([p[0] for p in parts], dim=0)
        scale = torch.cat([p[1].view(torch.uint8) for p in parts], dim=0)
        if shuffle:
            scale = fp4_utils.e8m0_shuffle(scale)
        scale = scale.view(dtypes.fp8_e8m0)
        return y, scale

    block_size = 32

    # Internally we always pack along the last dim. For RHS layout
    # (pack_dim=0) transpose the input here and the outputs at the end.
    transposed = False
    if pack_dim == 0:
        assert x.dim() == 2, "pack_dim=0 requires a 2D input tensor (K, N)"
        x = x.T.contiguous()
        transposed = True

    shape_original = x.shape
    x = x.view(-1, shape_original[-1])

    m, _n = x.shape
    x = x.view(-1, block_size)
    max_abs = torch.amax(torch.abs(x.float()), 1)

    # E8M0 block-scale dispatch via the generic helper; ``mode`` selects the
    # formula (RoundDown / RoundUp / Even / Ceil) and ``dtype`` selects the
    # ``max_pos`` / ``target_max_pow2`` / ``mbits`` constants -- see
    # MxScaleRoundMode docstring for cross-stack equivalences.
    try:
        scale_e8m0_biased = fp4_utils.f32_to_mx_e8m0_scale(
            max_abs, mode=round_mode, dtype=MxDtypeInt.FP4_E2M1
        )
    except ValueError as e:
        raise ValueError(
            "per_1x32_f4_quant: invalid "
            f"round_mode={round_mode!r} (type={type(round_mode).__name__}); "
            "expected 0 (RoundDown/FLOOR), 1 (RoundUp/RCEIL), "
            "2 (Even), 3 (Ceil), or any MxScaleRoundMode value."
        ) from e

    scale_f32 = fp4_utils.e8m0_to_f32(scale_e8m0_biased)

    y = x.float() / scale_f32.view(-1, 1)
    y = fp4_utils.f32_to_mxfp4(y)
    y = y.view(*shape_original[:-1], -1)
    scale = scale_e8m0_biased.view(m, -1).view(torch.uint8)
    if shuffle:
        scale = fp4_utils.e8m0_shuffle(scale)
    scale = scale.view(dtypes.fp8_e8m0)

    if transposed:
        y = y.T.contiguous()
        scale = scale.view(torch.uint8).T.contiguous().view(dtypes.fp8_e8m0)

    return y, scale


def per_1x32_i4_quant(weight, group_size=32):
    """Groupwise int4 [-7, 7] symmetric quantization along the last dim.

    Input  : weight       [..., N, K]
    Output : weight_qt    int8 container, same shape [..., N, K], values in [-7, 7]
             weight_scale bf16, shape [..., K // group_size, N] (G/N transposed)
    """
    *batch_dims, N, K = weight.shape
    G = K // group_size
    w_groups = weight.view(*batch_dims, N, G, group_size)
    w_group_max = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    w_scale_raw = (w_group_max / 7.0).squeeze(-1)
    weight_qt = (
        (w_groups / w_scale_raw.unsqueeze(-1))
        .round()
        .clamp(-7, 7)
        .to(dtypes.i8)
        .view(*batch_dims, N, K)
    )
    weight_scale = w_scale_raw.transpose(-1, -2).contiguous().to(dtypes.bf16)
    return weight_qt, weight_scale


def per_1x32_f4_quant_for_dot_scaled(
    lhs,
    rhs,
    quant_dtype=dtypes.fp4x2,
    shuffle=False,
    round_mode: RoundModeLike = MX_DEFAULT_ROUND_MODE,
):
    """Convenience function: quantize both LHS and RHS for ``tl.dot_scaled``.

    Handles the packing dimension automatically:
    - LHS A(M, K): packed along K (dim=-1) -> fp4=(M, K//2), scale=(M, K//32)
    - RHS B(K, N): packed along K (dim=0)  -> fp4=(K//2, N), scale=(K//32, N)

    Note: Triton 3.6+ expects rhs_scale in transposed form (N, K//32). Users
    should transpose the returned rhs_scale accordingly if using Triton >= 3.6.

    Args:
        lhs: LHS tensor of shape (M, K).
        rhs: RHS tensor of shape (K, N).
        round_mode: Scale rounding strategy, forwarded to
            :func:`per_1x32_f4_quant`. Default 1 (RoundUp / torchao RCEIL).

    Returns:
        Tuple of (lhs_fp4, lhs_scale, rhs_fp4, rhs_scale).
    """
    lhs_fp4, lhs_scale = per_1x32_f4_quant(
        lhs,
        quant_dtype=quant_dtype,
        shuffle=shuffle,
        pack_dim=-1,
        round_mode=round_mode,
    )
    rhs_fp4, rhs_scale = per_1x32_f4_quant(
        rhs,
        quant_dtype=quant_dtype,
        shuffle=shuffle,
        pack_dim=0,
        round_mode=round_mode,
    )
    return lhs_fp4, lhs_scale, rhs_fp4, rhs_scale


def per_1x32_f8_scale_f8_quant(
    x, scale=None, quant_dtype=dtypes.fp8, scale_type=dtypes.fp32, shuffle=False
):
    assert quant_dtype == dtypes.fp8
    block_size = 32
    dtypeMax = 448.0
    MAX_POW2 = int(torch.log2(torch.tensor(dtypeMax, dtype=torch.float32)).item())
    dtypeMax = 2.0**MAX_POW2

    shape_original = x.shape
    x = x.view(-1, shape_original[-1])

    m, _n = x.shape
    x = x.view(-1, block_size)
    max_abs = torch.amax(torch.abs(x.float()), 1)

    # fp8e8m0fnu_from_fp32_value
    if scale_type == dtypes.fp32:
        scale_f32 = max_abs / dtypeMax
        scale_e8m0_biased = None
    else:
        # Route the e8m0 path through the centralized MX scale API so this
        # reference honors MX_DEFAULT_ROUND_MODE (RoundUp / RCEIL =
        # ceil_pow2(amax / max_pos)), matching the HIP kernel's
        # fp_f32_to_e8m0_scale<kDefaultMxScaleRoundMode, FP8_E4M3{,_FNUZ}>.
        # The legacy f32_to_e8m0(amax / floor_pow2(max)) bypassed the default
        # and diverged by one exponent on ~1/8 of groups vs the RoundUp kernel.
        fp8_mx_dtype = (
            MxDtypeInt.FP8_E4M3_FNUZ if get_gfx() == "gfx942" else MxDtypeInt.FP8_E4M3
        )
        scale_e8m0_biased = fp4_utils.f32_to_mx_e8m0_scale(
            max_abs, mode=MX_DEFAULT_ROUND_MODE, dtype=fp8_mx_dtype
        )
        scale_f32 = fp4_utils.e8m0_to_f32(scale_e8m0_biased)

    y = x.float() / scale_f32.view(-1, 1)
    y = y.view(*shape_original[:-1], -1)
    if scale_type == dtypes.fp32:
        scale = scale_f32.view(m, -1)
    else:
        scale = scale_e8m0_biased.view(m, -1)  # .view(torch.uint8)
        if shuffle:
            scale = fp4_utils.e8m0_shuffle(scale)
    return y.to(quant_dtype), scale


def per_tensor_quant(
    x, scale=None, scale_dtype=dtypes.fp32, quant_dtype=dtypes.i8, dtypeMax=None
):
    x = x.to(dtypes.fp32)
    if scale is None:
        if dtypeMax is None:
            dtypeMax = get_dtype_max(quant_dtype)
        scale = torch.abs(x).max() / dtypeMax
    y = x / scale

    return y.to(quant_dtype), scale.view(1).to(scale_dtype)


def per_block_quant_wrapper(block_shape=(1, 128)):
    def decorator(per_token_quant_func):
        def wrapper(x, scale=None, quant_dtype=dtypes.i8):
            blk_m, blk_n = block_shape
            assert (
                x.shape[-1] % blk_n == 0
            ), f"block size {blk_n} not match {x.shape[-1]}"
            assert blk_m == 1, "only support 1xN block, TODO: support MxN"
            m, n = x.shape
            x = x.view(-1, blk_n)
            y, scale = per_token_quant_func(x, scale=scale, quant_dtype=quant_dtype)
            return y.view(m, n), scale.view(m, n // blk_n)

        return wrapper

    return decorator


@functools.lru_cache
def get_torch_quant(qType):
    tmp = {
        QuantType.No: lambda *a, **k: (a[0], None),
        QuantType.per_Tensor: per_tensor_quant,
        QuantType.per_Token: pertoken_quant,
        QuantType.per_1x32: per_1x32_f4_quant,
        QuantType.per_1x128: per_block_quant_wrapper((1, 128))(pertoken_quant),
        QuantType.per_256x128: per_block_quant_wrapper((256, 128))(pertoken_quant),
        QuantType.per_1024x128: per_block_quant_wrapper((1024, 128))(pertoken_quant),
    }

    def raise_NotImplementedError(*a, **k):
        raise NotImplementedError(f"unsupported quant type {qType=}")

    return tmp.get(qType, raise_NotImplementedError)


@functools.lru_cache
def get_hip_quant(qType):
    # `per_1x32` points to the dtype-aware MX entry so callers can do
    # `get_hip_quant(QuantType.per_1x32)(x, quant_dtype=dtypes.fp4x2)` for
    # MXFP4 or `quant_dtype=dtypes.fp8` for MXFP8. The legacy
    # `per_1x32_f4_quant_hip` thin wrapper is preserved separately for
    # external callers that imported it by name.
    tmp = {
        QuantType.No.value: lambda *a, **k: (a[0], None),
        QuantType.per_Tensor.value: per_tensor_quant_hip,
        QuantType.per_Token.value: per_token_quant_hip,
        QuantType.per_1x32.value: per_1x32_mx_quant_hip,
        QuantType.per_1x128.value: functools.partial(
            per_group_quant_hip, group_size=128
        ),
    }

    def raise_NotImplementedError(*a, **k):
        raise NotImplementedError(f"unsupported quant type {qType=}")

    return tmp.get(qType.value, raise_NotImplementedError)


@functools.lru_cache
def get_triton_quant(qType):
    tmp = {
        QuantType.No: lambda *a, **k: (a[0], None),
        QuantType.per_Tensor: per_tensor_quant_triton,
        QuantType.per_Token: per_token_quant_triton,
        QuantType.per_1x32: per_1x32_f4_quant_triton,
        QuantType.per_1x128: per_block_quant_wrapper((1, 128))(per_token_quant_triton),
    }

    def raise_NotImplementedError(*a, **k):
        raise NotImplementedError(f"unsupported quant type {qType=}")

    return tmp.get(qType, raise_NotImplementedError)


@torch_compile_guard(direct_eager=True)
def per_token_quant_hip(
    x: Tensor,
    scale: Tensor | None = None,
    quant_dtype: torch.dtype = dtypes.i8,
    num_rows: Tensor | None = None,
    num_rows_factor: int = 1,
) -> tuple[Tensor, Tensor]:
    """Dynamic per-token quantization of ``x`` to ``quant_dtype``: returns the
    quantized tensor and its fp32 scales, one per row (``[..., 1]``).

    Tensors must be dense (strided) and carry no neg or conj bit: a plain
    eager call runs this op's body without the torch.ops dispatch, and nothing
    on that path checks either.
    """
    shape = x.shape
    device = x.device
    if scale is None:
        scale = torch.empty((*shape[:-1], 1), dtype=dtypes.fp32, device=device)
    else:
        raise ValueError("unsupported: static per token quant")

    if 1:
        y = torch.empty(shape, dtype=quant_dtype, device=device)
        dynamic_per_token_scaled_quant(
            y, x, scale, num_rows=num_rows, num_rows_factor=num_rows_factor
        )
    elif quant_dtype == dtypes.i8:
        M, N = x.view(-1, shape[-1]).shape
        y = torch.empty((M, N), dtype=dtypes.i8, device=device)
        scale = torch.empty(M, dtype=dtypes.fp32, device=device)
        smooth_scale = torch.ones(N, dtype=dtypes.fp32, device=device)
        smoothquant_fwd(y, x, smooth_scale, scale)
        y = y.view(shape)
    else:
        raise ValueError(f"unsupported: {quant_dtype=}")
    # print("finished per token quant hip")
    return y, scale


# Capability marker: per_group_quant_hip / dynamic_per_group_scaled_quant and
# aiter.ops.rmsnorm.rmsnorm_quant / add_rmsnorm_quant accept
# `scale_layout_m32k4` (MXFP8 1x32 scale written in the gfx1250 ASM GEMM A-scale
# layout). The entry points are wrapped, so callers cannot inspect signatures.
SCALE_LAYOUT_M32K4_SUPPORTED = True


def _mx32_shuffled_scale(shape, scale_type, device):
    """Scale buffers for the MX-shuffled group-32 e8m0 layout.

    The shuffle writes 32-row x 8-group tiles (``mx_scale_shuffle_idx``), so the
    kernel needs ``pad32(rows) * pad8(K // 32)`` bytes even though callers see
    ``(*shape[:-1], K // 32)``. Returns ``(buf, view)``: ``buf`` is what the
    kernel writes, ``view`` is the contiguous caller-visible prefix of it.
    """
    scale_n = shape[-1] // 32
    rows = 1
    for d in shape[:-1]:
        rows *= d
    padded = (rows + 31) // 32 * 32 * ((scale_n + 7) // 8 * 8)
    buf = torch.empty(padded, dtype=scale_type, device=device)
    if padded != rows * scale_n:
        return buf, buf[: rows * scale_n].view(*shape[:-1], scale_n)
    return buf, buf.view(*shape[:-1], scale_n)


# Routed on a neutrally named layer, not on the public spelling: a route's
# contract is the decorated function's whole signature, so decorating
# `per_group_quant_hip` would put a backend-named function into a contract
# providers implement against. `rmsnorm` sits the same way, below its two
# public names.
def _per_group_quant_fake(
    x: Tensor,
    scale: Tensor | None = None,
    quant_dtype: torch.dtype = dtypes.i8,
    group_size: int = 128,
    transpose_scale: bool = False,
    num_rows: "torch.Tensor | None" = None,
    num_rows_factor: int = 1,
    scale_type: torch.dtype = dtypes.fp32,
    scale_layout_m32k4: bool = False,
) -> "tuple[Tensor, Tensor]":
    """Shapes only -- both results are freshly allocated here, so neither
    aliases an argument and registration has nothing to declare about them.

    ``transpose_scale`` shuffles the scale's contents inside the kernel and
    does not move its shape, so it does not appear below; the scale is
    allocated to the same shape either way.
    """
    shape = x.shape
    y = torch.empty(shape, dtype=quant_dtype, device=x.device)
    if scale_layout_m32k4:
        m = x.numel() // shape[-1]
        return y, torch.empty(
            ((m + 31) // 32 * 32, shape[-1] // 32), dtype=scale_type, device=x.device
        )
    if transpose_scale and scale_type == dtypes.fp8_e8m0 and group_size == 32:
        return y, _mx32_shuffled_scale(shape, scale_type, x.device)[1]
    return y, torch.empty(
        (*shape[:-1], shape[-1] // group_size), dtype=scale_type, device=x.device
    )


@_route(op="per_group_quant", version=1, fake=_per_group_quant_fake)
def _per_group_quant_routed(
    x: Tensor,
    scale: Tensor | None = None,
    quant_dtype: torch.dtype = dtypes.i8,
    group_size: int = 128,
    transpose_scale: bool = False,
    num_rows: "torch.Tensor | None" = None,
    num_rows_factor: int = 1,
    scale_type: torch.dtype = dtypes.fp32,
    scale_layout_m32k4: bool = False,
) -> "tuple[Tensor, Tensor]":
    """Quantize ``x`` in groups along its last axis, one scale per group.

    Returns ``(y, scale)`` -- a new ``quant_dtype`` tensor shaped like ``x``
    and its ``scale_type`` scales. Nothing is written through the arguments.

    Args:
        x: input; the last axis is split into ``group_size``-wide groups.
        scale: must be None -- a precomputed scale raises rather than being
            silently ignored.
        quant_dtype: output dtype.
        group_size: elements per group; 32, 64 or 128.
        transpose_scale: emit scales in the shuffled layout the ASM GEMMs
            read, rather than row-major.
        num_rows, num_rows_factor: quantize only the leading rows a device
            tensor names, for a batch whose real height the host does not know.
        scale_type: dtype of the returned scales.
        scale_layout_m32k4: MXFP8 1x32 with the scale in the gfx1250 ASM
            A-scale layout; needs fp8 output, ``group_size=32``, an e8m0
            ``scale_type`` and ``scale=None``.
    """
    shape = x.shape
    device = x.device
    if scale_layout_m32k4:
        # MXFP8 1x32 with the scale written in the gfx1250 ASM GEMM A-scale layout
        # (shuffle_mxfp8fp4_scale bytes). Rows are padded to 32; the kernel fills the pad.
        assert (
            quant_dtype == dtypes.fp8
            and group_size == 32
            and scale_type == dtypes.fp8_e8m0
            and scale is None
        ), "scale_layout_m32k4 needs fp8 output, group_size 32 and an e8m0 scale"
        m = x.numel() // shape[-1]
        scale = torch.empty(
            ((m + 31) // 32 * 32, shape[-1] // 32), dtype=scale_type, device=device
        )
        y = torch.empty(shape, dtype=quant_dtype, device=device)
        dynamic_per_group_scaled_quant(
            y, x, scale, group_size, num_rows=num_rows, scale_layout_m32k4=True
        )
        return y, scale
    # The kernel writes the MX-shuffled group-32 e8m0 scale in 32x8 tiles, past
    # the (*shape[:-1], K // 32) bytes the caller sees; it gets the padded buffer.
    kernel_scale = None
    if scale is None:
        if transpose_scale and scale_type == dtypes.fp8_e8m0 and group_size == 32:
            kernel_scale, scale = _mx32_shuffled_scale(shape, scale_type, device)
        else:
            scale = torch.empty(
                (*shape[:-1], shape[-1] // group_size), dtype=scale_type, device=device
            )
    else:
        raise ValueError("unsupported: static per token quant")
    assert group_size in [
        32,
        64,
        128,
    ], f"unsupported group size {group_size=}, only support [32, 64, 128]"
    y = torch.empty(shape, dtype=quant_dtype, device=device)
    if scale_type == dtypes.fp8_e8m0:
        dynamic_per_group_scaled_quant(
            y,
            x,
            scale if kernel_scale is None else kernel_scale,
            group_size,
            shuffle_scale=transpose_scale,
            num_rows=num_rows,
            num_rows_factor=num_rows_factor,
        )
    else:
        dynamic_per_token_scaled_quant(
            y,
            x.view(-1, group_size),
            scale,
            shuffle_scale=transpose_scale,
            num_rows=num_rows,
            num_rows_factor=num_rows_factor,
        )
    return y, scale


@torch_compile_guard()
def per_group_quant_hip(
    x: Tensor,
    scale: Tensor | None = None,
    quant_dtype: torch.dtype = dtypes.i8,
    group_size: int = 128,
    transpose_scale: bool = False,
    num_rows: "torch.Tensor | None" = None,
    num_rows_factor: int = 1,
    scale_type: torch.dtype = dtypes.fp32,
    scale_layout_m32k4: bool = False,
) -> "tuple[Tensor, Tensor]":
    """The historical spelling of ``per_group_quant``.

    The name predates a neutral one, so an ordinary call routes and a
    provider serves callers of this name without any of them changing.
    Returns ``(y, scale)``; nothing is written through the arguments.
    """
    return _per_group_quant_routed(
        x,
        scale,
        quant_dtype,
        group_size,
        transpose_scale,
        num_rows,
        num_rows_factor,
        scale_type,
        scale_layout_m32k4,
    )


def per_1x32_mx_quant_hip(
    x,
    scale=None,
    quant_dtype=dtypes.fp4x2,
    shuffle=False,
    num_rows: torch.Tensor | None = None,
    num_rows_factor=1,
    scale_type=None,
    scale_layout_m32k4: bool = False,
    hadamard_rotate=False,
):
    """1x32 per-group MX dynamic quant (HIP).

    Dispatches by ``quant_dtype``:
      * ``dtypes.fp4x2``: MXFP4, packed fp4x2 output ``(m, n // 2)``,
        e8m0-byte scale ``(m, ceil(n/32))`` (or padded to
        ``(pad256(m), pad8(ceil(n/32)))`` when ``shuffle=True``).
        ``scale_type`` is ignored -- fp4 always produces an e8m0 byte scale.
      * ``dtypes.fp8``: MXFP8, fp8 output ``(m, n)``. The scale layout is
        chosen by ``scale_type``:
            - ``dtypes.fp32`` (default for backward compat): continuous
              fp32 per-group scale ``(m, ceil(n/32))``.
            - ``dtypes.fp8_e8m0``: e8m0 byte scale ``(m, ceil(n/32))``
              (or padded ``(pad256(m), pad8(ceil(n/32)))`` when
              ``shuffle=True``). This is the byte layout consumed by
              ``mxfp4_moe_sort_hip`` and MXFP8 GEMM kernels, enabling the
              MXFP8 "split" path  (per_1x32 quant -> sorted-scale shuffle)
              that mirrors the existing MXFP4 split path.

    ``scale_layout_m32k4=True`` (fp4x2 output only here) writes the e8m0 scale
    straight into the gfx1250 ASM / FlyDSL GEMM A-scale layout, the bytes of
    :func:`aiter.ops.shuffle.shuffle_mxfp8fp4_scale`: ``(pad32(m), n // 32)``,
    pad rows 0x7F, ``shuffle`` ignored, ``n % 128 == 0``. fp8 output takes this
    layout through ``per_group_quant_hip(scale_layout_m32k4=True)``.

    ``hadamard_rotate=True`` (fp4x2 only) quantizes ``x`` rotated per group,
    i.e. ``x.view(m, n // 32, 32) @ (scipy.linalg.hadamard(32) / sqrt(32))``
    computed in fp32 and rounded to ``x.dtype``. The rotation is orthogonal, so
    a weight rotated the same way gives ``(x H)(w H)^T = x w^T``.

    The legacy ``per_1x32_f4_quant_hip`` is kept as a thin wrapper for
    backward compatibility.
    """
    m, n = x.shape
    assert n % 32 == 0, f"n={n} must be divisible by 32"
    assert (
        not hadamard_rotate or quant_dtype == dtypes.fp4x2
    ), "hadamard_rotate is fp4x2-only"
    device = x.device
    if scale_layout_m32k4:
        assert (
            quant_dtype == dtypes.fp4x2 and num_rows is None and scale is None
        ), "scale_layout_m32k4 here needs fp4x2 output, no num_rows and no static scale"
        assert (
            not hadamard_rotate
        ), "hadamard_rotate does not support scale_layout_m32k4"
        scale = torch.empty(
            ((m + 31) // 32 * 32, n // 32), dtype=torch.uint8, device=device
        ).view(dtypes.fp8_e8m0)
        y = torch.empty(m, n // 2, dtype=quant_dtype, device=device)
        dynamic_per_group_scaled_quant(
            y, x, scale, 32, num_rows=None, scale_layout_m32k4=True
        )
        return y, scale

    # MXFP8 with row-major e8m0 scales is `per_group_quant` at group 32: the same
    # buffers and the same kernel call, so the routed op runs it.
    if (
        quant_dtype == dtypes.fp8
        and scale_type == dtypes.fp8_e8m0
        and not shuffle
        and scale is None
        and not hadamard_rotate
    ):
        return _per_group_quant_routed(
            x,
            None,
            dtypes.fp8,
            32,
            False,
            num_rows,
            num_rows_factor,
            dtypes.fp8_e8m0,
            False,
        )

    # Per-dtype defaults / validation.
    if quant_dtype == dtypes.fp4x2:
        assert n % 2 == 0
        out_cols = n // 2
        # fp4 is always e8m0; ignore caller-supplied scale_type (or assert
        # it agrees) so the public surface stays simple.
        effective_scale_type = dtypes.fp8_e8m0
        if scale_type is not None and scale_type not in (dtypes.fp8_e8m0,):
            raise ValueError(
                f"per_1x32_mx_quant_hip: fp4x2 output requires e8m0 scale; "
                f"got scale_type={scale_type}"
            )
    elif quant_dtype == dtypes.fp8:
        out_cols = n
        effective_scale_type = scale_type if scale_type is not None else dtypes.fp32
        if effective_scale_type not in (dtypes.fp32, dtypes.fp8_e8m0):
            raise ValueError(
                f"per_1x32_mx_quant_hip: fp8 output expects scale_type in "
                f"{{fp32, fp8_e8m0}}, got {effective_scale_type}"
            )
        if shuffle and effective_scale_type == dtypes.fp32:
            raise NotImplementedError(
                "per_1x32_mx_quant_hip(quant_dtype=fp8, scale_type=fp32, "
                "shuffle=True): the fp32-scale path uses a transposed "
                "(scaleN, M) layout and is not supported through this "
                "wrapper. Pass scale_type=dtypes.fp8_e8m0 for the swizzled "
                "byte-scale layout, or use fused_dynamic_mxfp8_quant_moe_sort "
                "for the MoE-sort fused path."
            )
    else:
        raise ValueError(
            f"per_1x32_mx_quant_hip: unsupported quant_dtype {quant_dtype}, "
            f"expected one of (dtypes.fp4x2, dtypes.fp8)"
        )

    # Allocate scale buffer matching the requested layout.
    is_e8m0 = effective_scale_type == dtypes.fp8_e8m0
    if scale is None:
        if is_e8m0:
            if shuffle:
                scale = torch.empty(
                    (
                        (m + 255) // 256 * 256,
                        ((n + 31) // 32 + 7) // 8 * 8,
                    ),
                    dtype=torch.uint8,
                    device=device,
                ).view(dtypes.fp8_e8m0)
            else:
                scale = torch.empty(
                    (m, (n + 31) // 32),
                    dtype=torch.uint8,
                    device=device,
                ).view(dtypes.fp8_e8m0)
        else:
            scale = torch.empty(
                (m, (n + 31) // 32),
                dtype=dtypes.fp32,
                device=device,
            )
    else:
        raise ValueError("unsupported: static per token quant")
    y = torch.empty(m, out_cols, dtype=quant_dtype, device=device)
    # `dynamic_per_group_scaled_quant` is the canonical dtype-aware C entry;
    # the C++ host dispatches by `out.dtype()` (fp4/fp8/i8) and by
    # `scales.dtype()` (e8m0 vs fp32). The legacy
    # `dynamic_per_group_scaled_quant_fp4` symbol is retained as a
    # backward-compat forwarder for callers that import it directly.
    dynamic_per_group_scaled_quant(
        y,
        x,
        scale,
        32,
        shuffle_scale=shuffle,
        num_rows=num_rows,
        num_rows_factor=num_rows_factor,
        hadamard_rotate=hadamard_rotate,
    )
    return y, scale


def per_1x32_f4_quant_hip(
    x,
    scale=None,
    quant_dtype=dtypes.fp4x2,
    shuffle=False,
    num_rows: torch.Tensor | None = None,
    num_rows_factor=1,
    hadamard_rotate=False,
):
    """Backward-compat fp4-only wrapper around :func:`per_1x32_mx_quant_hip`.

    New code should call ``per_1x32_mx_quant_hip`` directly with the
    desired ``quant_dtype``; this wrapper exists so existing callers (and
    the ``get_hip_quant(QuantType.per_1x32)`` lookup before MXFP8 support
    was added) keep working unchanged.
    """
    assert (
        quant_dtype == dtypes.fp4x2
    ), "per_1x32_f4_quant_hip is fp4-only; use per_1x32_mx_quant_hip for fp8"
    return per_1x32_mx_quant_hip(
        x,
        scale=scale,
        quant_dtype=quant_dtype,
        shuffle=shuffle,
        num_rows=num_rows,
        num_rows_factor=num_rows_factor,
        hadamard_rotate=hadamard_rotate,
    )


def per_tensor_quant_hip(
    x,
    scale=None,
    quant_dtype=dtypes.i8,
    num_rows: torch.Tensor | None = None,
    num_rows_factor=1,
):
    # A static scale is applied to each row on its own, so rows past num_rows
    # cannot change the valid ones. A dynamic scale would be their max.
    if num_rows is not None and scale is None:
        raise NotImplementedError(
            "num_rows is not supported for per_tensor_quant_hip with a dynamic scale"
        )
    y = torch.empty(x.shape, dtype=quant_dtype, device=x.device)
    if quant_dtype in [dtypes.fp8, dtypes.i8]:
        if scale is None:
            scale = torch.empty(1, dtype=dtypes.fp32, device=x.device)
            dynamic_per_tensor_quant(y, x, scale)
        else:
            static_per_tensor_quant(y, x, scale)
    else:
        raise ValueError(f"unsupported: {quant_dtype=}")
    return y, scale.view(1)


def per_token_quant_triton(x, scale=None, quant_dtype=dtypes.i8):
    shape = x.shape
    device = x.device
    y = torch.empty(shape, dtype=quant_dtype, device=device)
    if scale is None:
        scale = torch.empty((*shape[:-1], 1), dtype=dtypes.fp32, device=device)
        triton.quant.dynamic_per_token_quant_fp8_i8(y, x.view(-1, x.shape[-1]), scale)
    else:
        raise ValueError("unsupported: static per token quant")

    return y, scale


def per_1x32_f4_quant_triton(x, scale=None, quant_dtype=dtypes.fp4x2, shuffle=False):
    assert quant_dtype == dtypes.fp4x2
    # y, scale = triton.quant.dynamic_mxfp4_quant(x)
    y, scale = fp4_utils.dynamic_mxfp4_quant(x, shuffle=shuffle)
    return y.view(quant_dtype), scale


def per_tensor_quant_triton(x, scale=None, quant_dtype=dtypes.i8):
    y = torch.empty(x.shape, dtype=quant_dtype, device=x.device)
    x = x.view(-1, x.shape[-1])
    if scale is None:
        scale = torch.zeros(1, dtype=dtypes.fp32, device=x.device)
        triton.quant.dynamic_per_tensor_quant_fp8_i8(y, x, scale)
    else:
        triton.quant.static_per_tensor_quant_fp8_i8(y, x, scale)
    return y, scale


@functools.lru_cache
def get_torch_act(aType):
    tmp = {
        ActivationType.No: lambda *a, **k: a[0],
        ActivationType.Silu: F.silu,
        ActivationType.Gelu: F.gelu,
        ActivationType.GeluTanh: lambda x: F.gelu(x, approximate="tanh"),
        ActivationType.Relu2: lambda x: F.relu(x) ** 2,
    }
    return tmp.get(aType, NotImplementedError)


def moe_smooth_per_token_scaled_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    smooth_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    block_m: int,
    local_expert_hash: torch.Tensor | None = None,
    shuffle_scale: bool = False,
    transpose_out: bool = False,
    is_balanced: bool = False,
) -> None:
    cu_num = get_cu_num()
    is_moe_stage1 = input.numel() != out.numel()
    M = input.shape[0]
    # The kernels read packed scales, ids and hash, and ignore strides.
    smooth_scale = smooth_scale.contiguous()
    if is_moe_stage1 and local_expert_hash is not None and M < cu_num * 8:
        topk_ids = topk_ids.contiguous()
        local_expert_hash = local_expert_hash.contiguous()
        if is_balanced:
            moe_smooth_per_token_scaled_quant_v1(
                out,
                input,
                scales,
                smooth_scale,
                topk_ids,
                shuffle_scale,
                local_expert_hash,
                transpose_out,
            )
        else:
            topk = topk_ids.shape[1]
            model_dim = input.shape[-1]
            smooth_per_token_scaled_quant(
                out.view(topk, M, model_dim).transpose(0, 1),
                input.view(M, 1, model_dim).expand(-1, topk, -1),
                scales,
                smooth_scale,
                topk_ids,
                smooth_scale_map_hash=local_expert_hash,
                enable_ps=True,
            )
    else:
        moe_smooth_per_token_scaled_quant_v2(
            out,
            input,
            scales,
            smooth_scale,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            block_m,
            shuffle_scale,
            transpose_out,
        )


@compile_ops("module_quant", develop=True)
def static_per_tensor_quant(out: Tensor, input: Tensor, scale: Tensor) -> None: ...


@compile_ops("module_quant", develop=True)
def dynamic_per_tensor_quant(out: Tensor, input: Tensor, scale: Tensor) -> None: ...


@compile_ops("module_quant", develop=True, direct_eager=True)
def dynamic_per_token_scaled_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    scale_ub: torch.Tensor | None = None,
    shuffle_scale: bool = False,
    num_rows: torch.Tensor | None = None,
    num_rows_factor: int = 1,
) -> None:
    """Tensors must be dense (strided) and carry no neg or conj bit: a plain
    eager call runs this op's body without the torch.ops dispatch, and nothing
    on that path checks either."""


@compile_ops("module_quant", develop=True)
def dynamic_per_group_scaled_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
    shuffle_scale: bool = True,
    num_rows: torch.Tensor | None = None,
    num_rows_factor: int = 1,
    scale_layout_m32k4: bool = False,
    hadamard_rotate: bool = False,
) -> None:
    """Dtype-aware per-group dynamic quant.

    ``out.dtype`` selects the element format; ``scales.dtype`` selects the
    scale format for fp8 output:
      * ``dtypes.fp4x2`` / ``torch.uint8`` -> MXFP4 (e8m0 byte scale)
      * ``dtypes.fp8``                      -> fp8, e8m0 or fp32 scale
        depending on ``scales.dtype``
      * ``dtypes.i8``                       -> int8 per-group (fp32 scale)

    For e8m0 scale output, ``shuffle_scale=True`` means the MX hardware
    scale-load swizzle when ``group_size == 32``, and a plain transpose
    (``(rows, scaleN) -> (scaleN, rows)`` byte layout) for other group
    sizes.

    For MXFP8 (fp8 output, e8m0 scales), NaN elements stay NaN and do not
    affect the scale. A group holding an Inf gets scale 2^127 (0xFE): its Inf
    becomes an FP8 NaN and its finite elements are scaled as usual.

    Only ``group_size`` in {32, 64, 128} is supported.

    ``scale_layout_m32k4=True`` (fp8 or fp4x2 output, e8m0 scale, ``group_size == 32``)
    writes the scale directly in the gfx1250 ASM / FlyDSL GEMM A-scale layout,
    i.e. the bytes of :func:`aiter.ops.shuffle.shuffle_mxfp8fp4_scale`:
    ``scales`` must hold ``(pad32(M), K // 32)`` bytes, the pad rows are written
    as 0x7F, and ``shuffle_scale`` is ignored.

    ``hadamard_rotate=True`` (fp4x2 output, ``group_size == 32``) rotates each
    group by the normalized 32-point Sylvester Hadamard matrix before
    quantizing it; see :func:`per_1x32_mx_quant_hip`.
    """


@compile_ops("module_quant", develop=True)
def dynamic_per_group_scaled_quant_fp4(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
    shuffle_scale: bool = True,
    num_rows: torch.Tensor | None = None,
    num_rows_factor: int = 1,
) -> None:
    """Backward-compat fp4x2-only forwarder; delegates to
    ``dynamic_per_group_scaled_quant``.

    Only support group_size in [32, 64, 128].
    """


@compile_ops("module_quant", develop=True)
def smooth_per_token_scaled_quant(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    smooth_scale: torch.Tensor,
    smooth_scale_map: torch.Tensor | None = None,
    shuffle_scale: bool = False,
    num_rows: torch.Tensor | None = None,
    num_rows_factor: int = 1,
    smooth_scale_map_hash: torch.Tensor | None = None,
    enable_ps: bool = True,
) -> None: ...


@compile_ops("module_quant", develop=True)
def moe_smooth_per_token_scaled_quant_v1(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    smooth_scale: torch.Tensor,
    smooth_scale_map: torch.Tensor,
    shuffle_scale: bool = False,
    smooth_scale_map_hash: torch.Tensor | None = None,
    transpose_out: bool = False,
) -> None:
    """
    v1: token loops along topk experts. Only supports moe stage1.
    """


@compile_ops("module_quant", develop=True)
def moe_smooth_per_token_scaled_quant_v2(
    out: torch.Tensor,
    input: torch.Tensor,
    scales: torch.Tensor,
    smooth_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    block_m: int,
    shuffle_scale: bool = False,
    transpose_out: bool = False,
) -> None:
    """
    v2: expert loops along sorted_token_ids. Supports both moe stage1 and stage2.
    """


@compile_ops("module_quant", develop=True)
def mxfp4_moe_sort_hip(
    out_scale: torch.Tensor,
    scale: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    cols: int,
) -> None:
    """
    MoE scale sorting with MXFP4 shuffle layout.
    """


def mxfp4_moe_sort_fwd(
    scale: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    cols: int,
):
    # Pad cols to multiple of 8 to match `mx_scale_shuffle_idx`'s
    # `scaleN_pad = pad8(scaleN)`. See note in `fused_dynamic_mx_quant_moe_sort`.
    scaleN_pad = ((cols + 31) // 32 + 7) // 8 * 8
    out_scale = torch.empty(
        (sorted_ids.shape[0] + 31) // 32 * 32,
        scaleN_pad,
        dtype=dtypes.fp8_e8m0,
        device=scale.device,
    )
    mxfp4_moe_sort_hip(out_scale, scale, sorted_ids, num_valid_ids, token_num, cols)
    return out_scale


@compile_ops("module_quant", develop=True)
def fused_dynamic_mx_quant_moe_sort_hip(
    out: torch.Tensor,
    scales: torch.Tensor,
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    block_m: int,
    total_routes: int,
    group_size: int = 32,
    sorted_weights: torch.Tensor | None = None,
) -> None:
    """
    HIP path for fused dynamic MX (fp4 or fp8) quantization and MoE scale
    sorting. The output dtype of ``out`` selects the quant target: fp4x2/uint8
    for MXFP4, fp8 for MXFP8.

    ``total_routes`` is ``token_num * topk``. A zero ``sorted_weights`` entry
    zeroes its route's row only where each route owns an input row (as many
    rows as routes); a row shared by a token's routes is always quantized.
    """


@compile_ops("module_quant", develop=True)
def fused_dynamic_mx_quant_moe_sort_hip_bounded(
    out: torch.Tensor,
    scales: torch.Tensor,
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    block_m: int,
    total_routes: int,
    num_experts_upper_bound: int,
    group_size: int = 32,
    sorted_weights: torch.Tensor | None = None,
) -> None:
    """Launch using a distribution-independent padded-row upper bound."""


@compile_ops("module_quant", develop=True)
def quant_mxfp4(
    inp: torch.Tensor,
    out_packed: torch.Tensor,
    out_scale: torch.Tensor,
    group_size: int = 32,
    round_mode: int = 0,
    e8m0_shuffle: bool = False,
    a16w4_shuffle: bool = False,
    gate_up: bool = False,
    shuffle_weight: bool = False,
) -> None: ...


def quant_mxfp4_hip(
    x: torch.Tensor,
    group_size: int = 32,
    round_mode: RoundModeLike = MX_DEFAULT_ROUND_MODE,
    e8m0_shuffle: bool = False,
    a16w4_shuffle: bool = False,
    gate_up: bool = False,
    shuffle_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HIP MXFP4 (E2M1) per-1x32 block-scale quantization.

    Production fast path. Numerical reference is :func:`per_1x32_f4_quant`;
    Triton variant is :func:`per_1x32_f4_quant_triton`. The C++ kernel lives
    in ``csrc/kernels/quant_mxfp4.cu`` and dispatches on the same
    :class:`MxScaleRoundMode` enum. PyTorch equivalent:
    ``torchao/prototype/mx_formats/{config,mx_tensor}.py``.

    When ``round_mode == RoundUp`` and no shuffle/gate_up flags are set, this
    routes to :func:`per_1x32_f4_quant_hip` (the default FP4 path using
    ``fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1> = ceil_pow2(amax/6)``).

    Args:
        x: Input tensor, 2D, contiguous, dtype ``float16`` or ``bfloat16``.
        group_size: Block size along the last dim (must divide ``cols``;
            spec = 32).
        round_mode: :class:`MxScaleRoundMode` or bare ``int`` 0..3
            (interchangeable). Default ``RoundUp`` (industry default:
            NV ROUND_UP / DSv4 Pro / FlashInfer / torchao RCEIL).
            See :class:`MxScaleRoundMode` for the four formulas and
            cross-stack mapping. (Note: ``Even`` mode uses
            HW builtin RNE on gfx950 vs SW round-half-away on gfx942.)
        e8m0_shuffle: Apply HW e8m0 scale shuffling layout.
        a16w4_shuffle: Apply A16W4 weight shuffling.
        gate_up: Pack gate / up activations together (MoE).
        shuffle_weight: Apply weight shuffling.

    Returns:
        ``(out_packed, out_scale)`` -- fp4 (``float4_e2m1fn_x2``) and e8m0
        (``float8_e8m0fnu``) tensors. With ``e8m0_shuffle=True`` the scale
        tensor is row/col-padded for the HW shuffle layout.
    """
    assert x.is_contiguous() and x.dim() == 2
    assert x.dtype in (torch.float16, torch.bfloat16)
    rows, cols = x.shape
    assert cols % group_size == 0

    # Normalise to the raw int the C++ ``static_cast<MxScaleRoundMode>(int)``
    # binding expects. ``MxScaleRoundMode`` is an ``IntEnum`` so this is also
    # a no-op (and a cheap one) for callers that already pass a bare int.
    try:
        round_mode_int = int(round_mode)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "quant_mxfp4_hip: invalid "
            f"round_mode={round_mode!r} (type={type(round_mode).__name__}); "
            "expected int in {0,1,2,3} or MxScaleRoundMode."
        ) from e

    # Default-mode fast path: per_1x32_f4_quant_hip ->
    # dynamic_per_group_scaled_quant_fp4 derives its scale via
    # fp_f32_to_e8m0_scale<kDefaultMxScaleRoundMode, FP4_E2M1>, so it is only
    # valid when the *requested* round_mode equals the project-wide default
    # (MX_DEFAULT_ROUND_MODE). Comparing against MX_DEFAULT_ROUND_MODE (not a
    # hard-coded RoundUp) keeps this routing correct if the default is ever
    # changed in lockstep with C++ kDefaultMxScaleRoundMode. Any non-default
    # mode falls through to the quant_mxfp4 kernel's explicit 4-way dispatch.
    # Skip on gfx942: dynamic_per_group_scaled_quant_fp4 requires
    # __Float4_e2m1fn_x2 which is not available on gfx942; fall through
    # to the quant_mxfp4 kernel instead.
    if (
        round_mode_int == MxScaleRoundModeInt.RoundUp
        and not a16w4_shuffle
        and not gate_up
        and not shuffle_weight
        and get_gfx() != "gfx942"
    ):
        return per_1x32_f4_quant_hip(x, shuffle=e8m0_shuffle)

    fp4x2 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    fp8_e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)

    out_packed = torch.empty(rows, cols // 2, dtype=fp4x2, device=x.device)

    scaleN = cols // group_size
    if e8m0_shuffle:
        scaleN_pad = ((scaleN + 7) // 8) * 8
        rows_pad = ((rows + 255) // 256) * 256
        out_scale = torch.empty(
            rows_pad, scaleN_pad, dtype=torch.uint8, device=x.device
        ).view(fp8_e8m0)
    else:
        out_scale = torch.empty(rows, scaleN, dtype=torch.uint8, device=x.device).view(
            fp8_e8m0
        )

    quant_mxfp4(
        x,
        out_packed,
        out_scale,
        group_size,
        round_mode_int,
        e8m0_shuffle,
        a16w4_shuffle,
        gate_up,
        shuffle_weight,
    )
    return out_packed, out_scale


def fused_dynamic_mx_quant_moe_sort(
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    topk: int,  # stage1 and stage2: same topk value
    block_size: int,
    quant_dtype: torch.dtype = dtypes.fp4x2,
    num_rows: torch.Tensor | None = None,
    group_size: int = 32,
    sorted_weights: torch.Tensor | None = None,
    num_experts_upper_bound: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified fused dynamic MX quant + MoE-sort entry (MXFP4 / MXFP8).

    Returns ``(out, scale)`` where:
      * ``out``:
          - ``dtypes.fp4x2`` -> ``(M, N // 2)`` packed fp4 (MXFP4)
          - ``dtypes.fp8``   -> ``(M, N)`` fp8 e4m3 (MXFP8)
      * ``scale``: ``(pad32(sorted_ids.shape[0]), N // group_size)`` e8m0
                   byte, swizzled to the GEMM tile layout consumed by MXFP4
                   / MXFP8 MoE GEMM kernels. The byte memory layout is
                   identical between MXFP4 and MXFP8 (see
                   ``mx_scale_shuffle_idx`` -- the swizzle formula is
                   dtype-agnostic), only the per-byte exponent value
                   differs based on the dtype's ``max_pow2`` constant.

    Dispatch:
      * Small ``M`` (or non-default ``group_size``): single fused HIP kernel
        ``fused_dynamic_mx_quant_moe_sort_hip`` which does quant + sort +
        swizzle in one pass. Saves a kernel launch but re-quantises each
        input row up to ``topk`` times.
      * Large ``M``: split path - one pass of ``per_1x32_mx_quant_hip`` to
        produce per-token unswizzled fp8_e8m0 scale, then ``mxfp4_moe_sort_hip``
        to sort + swizzle the byte tensor. The split kernel itself is dtype-
        agnostic for the byte shuffle step (same kernel handles both MXFP4
        and MXFP8 scale bytes). Wins at large ``M`` because the quant pass
        reads each input row exactly once instead of ``topk`` times.

    Threshold: stage1 cuts over at ``M = 8*256/topk``; stage2 cuts over at
    ``M = 8*1024/topk * topk = 8*1024``. The previous ``fused_dynamic_mxfp4_*``
    /``fused_dynamic_mxfp8_*`` entries are retained as thin wrappers for
    backward compatibility.

    ``num_experts_upper_bound`` caps the grid at a safe host-side bound without
    exceeding the legacy extent or reading a device count.
    """
    if quant_dtype not in (dtypes.fp4x2, dtypes.fp8):
        raise ValueError(
            f"fused_dynamic_mx_quant_moe_sort: unsupported quant_dtype "
            f"{quant_dtype}, expected one of (dtypes.fp4x2, dtypes.fp8)"
        )

    token_num_quant_moe_sort_switch = [
        8 * 256 / topk,  # stage1
        8 * 1024 / topk,  # stage2
    ]
    M, N = input.view(-1, input.shape[-1]).shape
    # Packed fp4x2 stores 2 elements per byte; fp8 is 1 elem per byte.
    out_cols = N // 2 if quant_dtype == dtypes.fp4x2 else N
    is_stage1 = M == token_num
    # `eff_topk` mirrors what the HIP launcher would infer from
    # `input.numel() / (cols * token_num)` (= 1 for stage1, original topk
    # for stage2). Used as `num_rows_factor` in the split path.
    eff_topk = 1 if is_stage1 else topk
    # Scale cols pad to multiple of 8 to match `mx_scale_shuffle_idx`'s
    # `scaleN_pad = pad8(scaleN)`. Without this, MX shapes with
    # `N/group_size` not divisible by 8 (e.g. inter_dim=384 -> scaleN=12)
    # trigger OOB writes in the kernel that uses the padded stride.
    # Padding columns `[scaleN_valid, scaleN_pad)` are NOT written by the
    # kernel (guarded by `scale_k < scaleN_valid`) and contain allocator
    # garbage; production GEMM consumers don't read them so this is safe.
    # Tests comparing byte-level equality must mask out those positions.
    scaleN_pad = ((N + group_size - 1) // group_size + 7) // 8 * 8
    scale = torch.empty(
        (sorted_ids.shape[0] + 31) // 32 * 32,
        scaleN_pad,
        dtype=dtypes.fp8_e8m0,
        device=input.device,
    )
    use_fused = (
        (is_stage1 and M <= token_num_quant_moe_sort_switch[0])
        or (not is_stage1 and M <= token_num_quant_moe_sort_switch[1] * eff_topk)
        or group_size != 32
    )
    if use_fused:
        out = torch.empty(M, out_cols, dtype=quant_dtype, device=input.device)
        # The routing top-k goes in explicitly: at stage1 ``input`` has only M
        # rows, from which the HIP kernel would infer a top-k of 1.
        common = (out, scale, input, sorted_ids, num_valid_ids, token_num, block_size)
        if num_experts_upper_bound is None:
            fused_dynamic_mx_quant_moe_sort_hip(
                *common, token_num * topk, group_size, sorted_weights
            )
        else:
            fused_dynamic_mx_quant_moe_sort_hip_bounded(
                *common,
                token_num * topk,
                num_experts_upper_bound,
                group_size,
                sorted_weights,
            )
    else:
        # Split path: per-token quant produces unswizzled e8m0 byte scale,
        # then `mxfp4_moe_sort_hip` (dtype-agnostic byte shuffle) sorts +
        # swizzles it into the GEMM-consumed tile layout.
        # `per_1x32_mx_quant_hip` handles both fp4 (always e8m0 scale) and
        # fp8 (with `scale_type=fp8_e8m0` for the byte-scale split path).
        scale_type = dtypes.fp8_e8m0 if quant_dtype == dtypes.fp8 else None
        out, scale_per_token = per_1x32_mx_quant_hip(
            input,
            scale=None,
            quant_dtype=quant_dtype,
            scale_type=scale_type,
            shuffle=False,
            num_rows=num_rows,
            num_rows_factor=eff_topk,
        )
        mxfp4_moe_sort_hip(
            scale, scale_per_token, sorted_ids, num_valid_ids, token_num, N
        )
    return out, scale


def fused_dynamic_mxfp4_quant_moe_sort(
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    topk: int,  # stage1 and stage2: same topk value
    block_size: int,
    num_rows: torch.Tensor | None = None,
    group_size: int = 32,
    sorted_weights: torch.Tensor | None = None,
    num_experts_upper_bound: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compat wrapper around :func:`fused_dynamic_mx_quant_moe_sort`.

    Forces ``quant_dtype=dtypes.fp4x2``; same dispatch + behaviour as the
    unified entry. New code should call ``fused_dynamic_mx_quant_moe_sort``
    directly with the desired ``quant_dtype``.
    """
    return fused_dynamic_mx_quant_moe_sort(
        input=input,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token_num,
        topk=topk,
        block_size=block_size,
        quant_dtype=dtypes.fp4x2,
        num_rows=num_rows,
        group_size=group_size,
        sorted_weights=sorted_weights,
        num_experts_upper_bound=num_experts_upper_bound,
    )


def fused_dynamic_mxfp8_quant_moe_sort(
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    topk: int,
    block_size: int,
    num_rows: torch.Tensor | None = None,
    group_size: int = 32,
    sorted_weights: torch.Tensor | None = None,
    num_experts_upper_bound: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compat wrapper around :func:`fused_dynamic_mx_quant_moe_sort`.

    Forces ``quant_dtype=dtypes.fp8``; same dispatch + behaviour as the
    unified entry. New code should call ``fused_dynamic_mx_quant_moe_sort``
    directly with ``quant_dtype=dtypes.fp8``.

    Returns (fp8_out, e8m0_scale) with the scale tensor laid out as
    (pad32(M_o), N_o) fp8_e8m0 -- the same byte layout the FlyDSL stage1/stage2
    GEMM consumes. ``topk`` is accepted for parity with the fp4 wrapper but
    is inferred inside the HIP launcher from ``input.numel() / (cols * token_num)``.

    Note: ``num_rows`` was not part of the original signature but is exposed
    here so callers benefit from the new split-path dispatch on large ``M``
    without a separate update. Set to ``None`` to match the previous
    behaviour exactly.
    """
    return fused_dynamic_mx_quant_moe_sort(
        input=input,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=token_num,
        topk=topk,
        block_size=block_size,
        quant_dtype=dtypes.fp8,
        num_rows=num_rows,
        group_size=group_size,
        sorted_weights=sorted_weights,
        num_experts_upper_bound=num_experts_upper_bound,
    )


@compile_ops("module_quant", develop=True)
def partial_transpose(
    out: Tensor,
    input: Tensor,
    num_rows: Tensor,
) -> None: ...


@compile_ops(
    "module_dsv4_rotate_quant", fc_name="rotate_activation_fp4quant", develop=True
)
def _rotate_activation_fp4quant(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    group_size: int = 32,
    shuffle_scale: bool = True,
) -> None:
    """Hadamard-rotate activation, then FP4-quantize into packed ``out`` + e8m0 ``scale``."""


@compile_ops("module_dsv4_rotate_quant", fc_name="rotate_activation", develop=True)
def _rotate_activation_bf16(
    out: torch.Tensor,
    input: torch.Tensor,
) -> None:
    """Apply Walsh-Hadamard transform along last dim with 1/sqrt(N) scaling."""


def rotate_activation(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    group_size: int | None = None,
    shuffle_scale: bool = True,
) -> None:
    """Walsh-Hadamard transform along the last dim (1/sqrt(N) scaling),
    dispatching on ``out.dtype``:

    - bf16/fp16 ``out``: plain hadamard rotate in place (``scale`` ignored).
    - ``fp4x2`` ``out``: hadamard-rotate then FP4-quantize into packed ``out``
      + e8m0 ``scale`` (``scale`` required; ``group_size`` defaults to 32).
      ``shuffle_scale`` selects the dsv4 preshuffled scale layout.
    """
    if out.dtype == dtypes.fp4x2:
        assert scale is not None, "fp4 rotate_activation requires `scale`"
        _rotate_activation_fp4quant(
            out,
            scale,
            input,
            group_size=32 if group_size is None else group_size,
            shuffle_scale=shuffle_scale,
        )
    else:
        _rotate_activation_bf16(out, input)


@compile_ops(
    "module_dsv4_rotate_quant", fc_name="rope_rotate_activation_fp4quant", develop=True
)
def _rope_rotate_activation_fp4quant(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    group_size: int = 32,
    scale_layout: str = "none",
    do_rotate_act: bool = True,
    round_rope: bool = False,
) -> None:
    """Apply GPT-J style (interleaved) RoPE to trailing ``rope_dim``,
    Hadamard-rotate, then FP4-quantize into packed ``out`` + e8m0 ``scale``."""


@compile_ops("module_dsv4_rotate_quant", fc_name="rope_rotate_activation", develop=True)
def _rope_rotate_activation_bf16(
    out: torch.Tensor,
    input: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    do_rotate_act: bool = True,
) -> None:
    """Apply GPT-J style (interleaved) RoPE to trailing ``rope_dim``, then Hadamard-rotate."""


@compile_ops(
    "module_dsv4_rotate_quant", fc_name="rope_rotate_activation_fp8quant", develop=True
)
def _rope_rotate_activation_fp8quant(
    out: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    group_size: int = 128,
    do_rotate_act: bool = True,
) -> None:
    """Apply interleaved RoPE to trailing ``rope_dim``, Hadamard-rotate, then
    fp8-quantize: ``out`` is fp8 and ``scale`` (``[m, dim // group_size]`` fp32)
    receives the per-(row, ``1 x group_size``) block scales ``scale = absMax / fp8_max``.
    """


def rope_rotate_activation(
    out: torch.Tensor,
    input: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    out_scale: torch.Tensor | None = None,
    group_size: int | None = None,
    scale_layout: str | bool | None = None,
    do_rotate_act: bool = True,
    round_rope: bool = False,
    *,
    shuffle_scale: bool | None = None,
) -> None:
    """Apply GPT-J style (interleaved) RoPE to trailing ``rope_dim``, then
    Hadamard-rotate, dispatching on ``out.dtype``:

    - bf16/fp16 ``out``: plain rope+hadamard in place (``scale`` ignored).
    - ``fp4x2`` ``out``: FP4-quantize into packed ``out`` + e8m0 ``scale``
      (``scale`` required; ``group_size`` defaults to 32). ``scale_layout``
      selects ``"none"`` (natural rows), ``"flydsl"`` (dsv4 preshuffle), or
      ``"opus"`` (gfx950 scales [T, 2, 32, H/16], requiring H=32 or 64,
      D=128, group_size=32). Omitting it preserves the legacy FlyDSL layout.
      The legacy ``shuffle_scale`` keyword and positional bool are accepted:
      True selects ``"flydsl"``, False selects ``"none"``. Do not supply both
      ``scale_layout`` and ``shuffle_scale``.
    - ``fp8`` ``out``: per-(row, 1xGROUP) fp8-quantize into ``out`` + fp32
      ``scale`` (``scale`` required; ``group_size`` defaults to 128).

    When ``do_rotate_act`` is False, the Hadamard rotate is skipped and only
    RoPE (plus any quantization) is applied. ``round_rope`` (fp4 only) rounds
    the rotated values to ``input``'s dtype before quantizing them, as a model
    whose RoPE writes its output back in that dtype has them.
    """
    if out.dtype == dtypes.fp4x2:
        assert out_scale is not None, "fp4 rope_rotate_activation requires `out_scale`"
        if shuffle_scale is not None:
            if scale_layout is not None:
                raise ValueError("pass only one of scale_layout and shuffle_scale")
            if not isinstance(shuffle_scale, bool):
                raise TypeError("shuffle_scale must be a bool")
            scale_layout = shuffle_scale
        if scale_layout is None:
            scale_layout = "flydsl"
        elif isinstance(scale_layout, bool):
            scale_layout = "flydsl" if scale_layout else "none"
        if scale_layout not in ("none", "flydsl", "opus"):
            raise ValueError(
                f"scale_layout must be none|flydsl|opus, got {scale_layout!r}"
            )
        _rope_rotate_activation_fp4quant(
            out,
            out_scale,
            input,
            cos,
            sin,
            positions,
            rope_dim,
            group_size=32 if group_size is None else group_size,
            scale_layout=scale_layout,
            do_rotate_act=do_rotate_act,
            round_rope=round_rope,
        )
    elif out.dtype == dtypes.fp8:
        assert out_scale is not None, "fp8 rope_rotate_activation requires `out_scale`"
        _rope_rotate_activation_fp8quant(
            out,
            out_scale,
            input,
            cos,
            sin,
            positions,
            rope_dim,
            group_size=128 if group_size is None else group_size,
            do_rotate_act=do_rotate_act,
        )
    else:
        _rope_rotate_activation_bf16(
            out, input, cos, sin, positions, rope_dim, do_rotate_act=do_rotate_act
        )


@compile_ops("module_dsv4_rotate_quant", develop=True)
def rmsnorm_rope_rotate_activation_fp4quant_kvcache(
    kvcache: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    epsilon: float,
    rope_dim: int,
    kv_block_size: int = 16,
    group_size: int = 32,
    shuffle_scale: bool = True,
    do_rotate_act: bool = False,
) -> None:
    """Fused RMSNorm, RoPE, optional Hadamard rotate, FP4 quant, and KV cache write.

    When ``shuffle_scale`` is True, writes FlyDSL KV preshuffle layout:
    kvcache [num_blocks, k_tiles, 4, kv_block_size, 16],
    scale [num_blocks, k_tiles, 4, kv_block_size].

    ``slot_mapping`` (int64 [num_tokens]) scatters each token to its paged KV
    slot ``slot_mapping[token]`` (= physical_block * kv_block_size + offset); a
    negative entry marks a padded token whose write is skipped.
    """
