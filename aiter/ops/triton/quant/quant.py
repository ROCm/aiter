# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

import torch
import triton

from aiter.ops.triton._triton_kernels.quant.quant import (
    _dynamic_mxfp4_quant_blockscale_kernel,
    _dynamic_mxfp4_quant_kernel,
    _dynamic_mxfp8_quant_kernel,
    _dynamic_mxfp8_quant_n32k4_mbn_kernel,
    _dynamic_nvfp4_quant_kernel,
    _dynamic_per_tensor_quant_fp8_i8_kernel,
    _dynamic_per_token_quant_fp8_i8_kernel,
    _fp8_legacy_to_mxfp8_kernel,
    _mxfp4_quant_op,
    _mxfp8_quant_op,
    _nvfp4_quant_op,
    _static_per_tensor_quant_fp8_i8_kernel,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.quant_config_utils import get_quant_config
from aiter.ops.triton.utils.types import e4m3_dtype

__all__ = [
    "_mxfp4_quant_op",
    "_mxfp8_quant_op",
    "_nvfp4_quant_op",
    "dynamic_mxfp4_quant",
    "dynamic_mxfp4_quant_blockscale",
    "dynamic_mxfp8_quant",
    "dynamic_mxfp8_quant_n32k4_mbn",
    "dynamic_nvfp4_quant",
    "dynamic_per_tensor_quant_fp8_i8",
    "dynamic_per_token_quant_fp8_i8",
    "fp8_legacy_to_mxfp8",
    "static_per_tensor_quant_fp8_i8",
]

_MXFP8_QUANT_BLOCK_SIZE = 32
_MXFP8_LEGACY_BLOCK_SIZE = 128

# scaling_mode -> SCALING_MODE of _mxfp4_quant_op.
_MXFP4_SCALING_MODES = {"even": 0, "ceil": 1, "roundup": 2}


_LOGGER = AiterTritonLogger()


@functools.lru_cache(maxsize=1)
def _has_scaled_downcast() -> bool:
    # Older Triton builds lack Gluon or this API; selecting the gfx950 kernel
    # makes MXFP4/MXFP8 model loading fail at compile time.
    try:
        from triton.experimental.gluon import language as gl
    except ImportError:
        return False

    cdna4 = getattr(getattr(gl, "amd", None), "cdna4", None)
    return callable(getattr(cdna4, "scaled_downcast", None))


def _use_gluon(backend: str | None, supported: bool, requirement: str) -> bool:
    # None picks Gluon where supported; "triton" and "gluon" force that kernel.
    if backend not in (None, "triton", "gluon"):
        raise ValueError(f"Unknown backend {backend!r}; use None, 'triton' or 'gluon'")
    if backend == "gluon" and not supported:
        raise RuntimeError(f"The Gluon backend requires {requirement}")
    return supported if backend is None else backend == "gluon"


def static_per_tensor_quant_fp8_i8(
    qx: torch.Tensor,
    x_in: torch.Tensor,
    scale_in: torch.Tensor,
):
    """
    Quantizes tensor using the provided scale to int8 or fp8

    Parameters:
    - qx: Output tensor of same shape as x_in. Must be fp8 or int8 dtype and allocated by the caller
    - x_in: Input tensor of shape (M, N).
    - scale_in: Input Scale tensor of shape (1,) and dtype fp32

    Returns:
    - qx: Quantized output values.
    """
    _LOGGER.info("STATIC_PER_TENSOR_QUANT_FP8_I8: x=%s", tuple(x_in.shape))
    assert scale_in.numel() == 1  # only single scale value
    # per_tensor_quant_triton hands in a 2D x with an N-D qx, so view both as 2D
    # rather than trusting qx.stride(0); .view still writes the caller's buffer.
    x2d = x_in if x_in.ndim == 2 else x_in.view(-1, x_in.shape[-1])
    q2d = qx if qx.ndim == 2 else qx.view(-1, qx.shape[-1])
    assert x2d.shape == q2d.shape, f"{tuple(x2d.shape)=} != {tuple(q2d.shape)=}"

    rows, cols = x2d.shape
    cols_pow2 = triton.next_power_of_2(cols)
    if cols_pow2 >= 2048:
        # Wide rows: one program per row segment, as many columns at a time as
        # fit. Packing rows on top of this only shrinks the grid.
        BLOCK_N = min(cols_pow2, 4096)
        BLOCK_M = 1
    else:
        # Narrow rows: a row per program leaves the grid too small and each
        # program too short, so stack rows up to a ~2K-element tile.
        BLOCK_N = min(cols_pow2, 512)
        BLOCK_M = max(1, min(triton.next_power_of_2(rows), 2048 // BLOCK_N))
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(cols, BLOCK_N))
    _static_per_tensor_quant_fp8_i8_kernel[grid](
        q2d,
        x2d,
        scale_in,
        rows,
        cols,
        x2d.stride(0),
        x2d.stride(1),
        q2d.stride(0),
        q2d.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return qx


def dynamic_per_tensor_quant_fp8_i8(
    qx: torch.Tensor, x_in: torch.Tensor, scale_out: torch.Tensor
):
    """
    Calculate per tensor scale and then uses the scale to quantize input tensor to fp8 or int8

    Parameters:
    - x_in: Input tensor of shape (M, N).
    - qx: Output tensor of same shape as x_in. Must be fp8 or int8 dtype and allocated by the caller
    - scale_out: Output scale tensor of shape (1,), dtype fp32 and allocated by the caller

    Returns:
    - qx: Quantized output values of shape (M, N) with dtype fp8 or int8
    - scale_out: Single scale value of shape (1,)
    """
    _LOGGER.info("DYNAMIC_PER_TENSOR_QUANT_FP8_I8: x=%s", tuple(x_in.shape))
    rows = x_in.shape[0]
    cols = x_in.shape[1]
    NUM_COL_POW2 = triton.next_power_of_2(cols)
    _dynamic_per_tensor_quant_fp8_i8_kernel[(rows,)](
        x_in,
        scale_out,
        cols,
        x_in.stride(0),
        NUM_COL_POW2=NUM_COL_POW2,
        DTYPE_MAX=(
            torch.finfo(qx.dtype).max
            if torch.is_floating_point(qx)
            else torch.iinfo(qx.dtype).max
        ),
    )

    static_per_tensor_quant_fp8_i8(qx, x_in, scale_out)

    return qx, scale_out


def dynamic_per_token_quant_fp8_i8(
    qx: torch.Tensor,
    x_in: torch.Tensor,
    scale_out: torch.Tensor,
):
    """
    Quantizes tensor using the provided scale

    Parameters:
    - x_in: Input tensor of shape (M, N).
    - dtype_max: Optional parameter which specifies the max value of the dtype of x_in.
    - qx: Output tensor of same shape as x_in. Must be fp8 dtype and allocated by the caller
    - scale_out: Output scale tensor of shape (M,) dtype fp32 and allocated by the caller

    Returns:
    - qx: Quantized output values.
    - scale_out: Scale tensor of shape (M, )
    """
    _LOGGER.info("DYNAMIC_PER_TOKEN_QUANT_FP8_I8: x=%s", tuple(x_in.shape))
    rows = x_in.shape[0]
    cols = x_in.shape[1]
    NUM_COL_POW2 = triton.next_power_of_2(cols)
    grid = (rows,)
    _dynamic_per_token_quant_fp8_i8_kernel[grid](
        qx,
        scale_out,
        x_in,
        cols,
        x_in.stride(0),
        NUM_COL_POW2=NUM_COL_POW2,
        DTYPE_MAX=(
            torch.finfo(qx.dtype).max
            if torch.is_floating_point(qx)
            else torch.iinfo(qx.dtype).max
        ),
    )

    return qx, scale_out


def dynamic_mxfp4_quant(
    x: torch.Tensor,
    scaling_mode: str = "even",
    x_fp4: torch.Tensor | None = None,
    blockscale_e8m0: torch.Tensor | None = None,
    *,
    use_sr: bool = False,
    philox_seed: int | None = None,
    philox_offset: int = 0,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a two-dimensional tensor to row-wise MXFP4.

    Args:
        x: The input tensor, typically fp16, bf16, or fp32. Stochastic
            rounding currently supports bf16 and fp32.
        scaling_mode: The method to calculate MX block scaling.
            - "even" (default): `even_round` in `quark.torch.quantization.utils`.
            - "ceil": 2^ceil(log2(amax / 6)), so no value saturates.
            - "roundup": the scale of `per_1x32_f4_quant_hip`, "ceil" with the
              block amax floored at 1e-10 as there.
            The Gluon kernels compute "even" only, so "ceil" and "roundup" run
            the Triton kernel. use_sr=True supports "even" only.
        x_fp4, blockscale_e8m0: Optional pre-allocated uint8 outputs, shaped
            (M, N // 2) and (M, ceil(N / 32)). N need not be a multiple of 32
            (only (N // 2) % 2 == 0 is asserted); a trailing partial block still
            gets its own scale column, so the scale width is the ceiling, not
            N // 32. Allocated column-major when omitted.
        use_sr: Use gfx950 native stochastic rounding for the E2M1 payload.
            The E8M0 scale remains deterministic round-to-nearest-even.
        philox_seed: Non-negative Philox seed. Required when ``use_sr=True``.
        philox_offset: Non-negative starting Philox counter. Callers must use
            disjoint counter ranges across launches that require independent
            rounding noise. One counter supplies four packed E2M1 pairs.
        backend: None picks the Gluon kernel where supported (gfx950 with bf16
            input and ``use_sr=False``, or gfx1250, both with
            ``scaling_mode="even"``) and the Triton kernel elsewhere. "triton"
            or "gluon" forces that kernel; "gluon" raises RuntimeError where
            unsupported.

    Returns:
        A tuple ``(x_fp4, blockscale_e8m0)``. The payload has shape
        ``(M, N // 2)`` and dtype uint8. The raw E8M0 scale has shape
        ``(M, ceil(N / 32))`` and dtype uint8.

    Raises:
        TypeError: If stochastic rounding receives an unsupported dtype or
            non-integer Philox argument.
        ValueError: If ``scaling_mode`` or ``backend`` is unknown, or
            stochastic-rounding arguments or shape are invalid.
        RuntimeError: If stochastic rounding is requested outside gfx950, or
            ``backend="gluon"`` is not supported for this call.

    By default, gfx950 with bf16 input (and use_sr=False) uses a Gluon kernel
    with the native hw-cvt instruction, and gfx1250 uses a TDM Gluon kernel;
    other dtypes/archs, any use_sr=True call and the "ceil" and "roundup"
    scaling modes use the plain Triton kernel.
    """
    _LOGGER.info("DYNAMIC_MXFP4_QUANT: x=%s use_sr=%s", tuple(x.shape), use_sr)
    if scaling_mode not in _MXFP4_SCALING_MODES:
        raise ValueError(
            f"scaling_mode must be one of {tuple(_MXFP4_SCALING_MODES)}, "
            f"got {scaling_mode!r}"
        )
    if use_sr and x.dim() != 2:
        raise ValueError(f"use_sr=True requires a 2-D tensor, got {x.dim()} dimensions")
    # Assume x is 2D-Tensor for now
    M, N = x.shape

    # This is fixed by spec for MXFP4. Do not tune this.
    MXFP4_QUANT_BLOCK_SIZE = 32

    if use_sr:
        if scaling_mode != "even":
            raise ValueError(
                "use_sr=True requires scaling_mode='even', " f"got {scaling_mode!r}"
            )
        if x.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                "use_sr=True requires bfloat16 or float32 input, " f"got {x.dtype}"
            )
        if M <= 0 or N <= 0:
            raise ValueError(
                f"use_sr=True requires non-empty input, got {tuple(x.shape)}"
            )
        if N % MXFP4_QUANT_BLOCK_SIZE != 0:
            raise ValueError(
                "use_sr=True requires x.shape[1] to be divisible by "
                f"{MXFP4_QUANT_BLOCK_SIZE}, got {N}"
            )
        if arch_info.get_arch() != "gfx950":
            raise RuntimeError("MXFP4 stochastic rounding requires gfx950")
        if philox_seed is None:
            raise ValueError("philox_seed is required when use_sr=True")
        if not isinstance(philox_seed, int) or not isinstance(philox_offset, int):
            raise TypeError("philox_seed and philox_offset must be integers")
        max_counter = (1 << 63) - 1
        counters_used = M * N // 8
        if not 0 <= philox_seed <= max_counter:
            raise ValueError("philox_seed must be in [0, 2**63 - 1]")
        max_offset = (1 << 63) - counters_used
        if not 0 <= philox_offset <= max_offset:
            raise ValueError(
                "philox_offset must be non-negative and leave room for all counters"
            )
    elif philox_seed is not None or philox_offset != 0:
        raise ValueError("Philox arguments are only valid when use_sr=True")
    else:
        assert (N // 2) % 2 == 0

    if x_fp4 is None:
        x_fp4 = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    else:
        assert x_fp4.shape == (M, N // 2) and x_fp4.dtype == torch.uint8
    n_scales = (N + MXFP4_QUANT_BLOCK_SIZE - 1) // MXFP4_QUANT_BLOCK_SIZE
    if blockscale_e8m0 is None:
        blockscale_e8m0 = torch.empty(
            (n_scales, M),
            dtype=torch.uint8,
            device=x.device,
        ).T
    else:
        assert (
            blockscale_e8m0.shape == (M, n_scales)
            and blockscale_e8m0.dtype == torch.uint8
        )

    even_scale = scaling_mode == "even"
    # Every gfx1250 input has a Gluon kernel for the "even" scale.
    if arch_info.get_arch() in ("gfx1250", "gfx1250-strict") and _use_gluon(
        backend, even_scale, "scaling_mode='even'"
    ):
        from aiter.ops.triton._gluon_kernels.gfx1250.quant.quant import (
            gluon_dynamic_mxfp4_quant_kernel_gfx1250,
        )

        cfg = get_quant_config("MXFP4", M=M, N=N)
        NUM_ITER = cfg["NUM_ITER"]
        BLOCK_SIZE_M = cfg["BLOCK_SIZE_M"]
        BLOCK_SIZE_N = cfg["BLOCK_SIZE_N"]
        NUM_WARPS = cfg["NUM_WARPS"]

        # CTAs go round-robin over the 8 XCDs. With grid dim 0 a multiple of 8, all
        # CTAs of a row block run on one XCD, so no cache line of the payload or
        # scales is written from two XCDs (2x faster). CTAs past M exit.
        grid = (
            triton.cdiv(triton.cdiv(M, BLOCK_SIZE_M), 8) * 8,
            triton.cdiv(N, BLOCK_SIZE_N * NUM_ITER),
        )

        gluon_dynamic_mxfp4_quant_kernel_gfx1250[grid](
            x,
            x_fp4,
            blockscale_e8m0,
            *x.stride(),
            *x_fp4.stride(),
            *blockscale_e8m0.stride(),
            M=M,
            N=N,
            MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
            EVEN_M=M % BLOCK_SIZE_M == 0,
            EVEN_N=N % BLOCK_SIZE_N == 0,
            # TDM scale store: row-major scales, >= 2 rows per tile and >= 8 B per
            # row (the padded LDS layout needs an interval of >= 2 dwords); it
            # measured faster only for N > 2048.
            SCALE_TDM=(
                blockscale_e8m0.stride(1) == 1
                and BLOCK_SIZE_N >= 256
                and BLOCK_SIZE_M >= 2
                and N > 2048
            ),
            NUM_ITER=NUM_ITER,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            num_warps=NUM_WARPS,
        )
    # The gfx950 Gluon kernel only supports bf16 (hw-cvt), no use_sr and the
    # "even" scale; everything else uses the Triton path below.
    elif _use_gluon(
        backend,
        arch_info.get_arch() == "gfx950"
        and x.dtype == torch.bfloat16
        and not use_sr
        and even_scale
        and _has_scaled_downcast(),
        "gfx950, bf16 input, use_sr=False, scaling_mode='even' and Triton "
        "gl.amd.cdna4.scaled_downcast",
    ):
        from aiter.ops.triton._gluon_kernels.gfx950.quant.quant import (
            gluon_dynamic_mxfp4_quant_kernel_gfx950,
        )

        cfg = get_quant_config("MXFP4", M=M, N=N)
        NUM_ITER = cfg["NUM_ITER"]
        BLOCK_SIZE_M = cfg["BLOCK_SIZE_M"]
        BLOCK_SIZE_N = cfg["BLOCK_SIZE_N"]
        NUM_WARPS = cfg["NUM_WARPS"]
        NUM_STAGES = cfg["NUM_STAGES"]

        grid = (
            triton.cdiv(M, BLOCK_SIZE_M),
            triton.cdiv(N, BLOCK_SIZE_N * NUM_ITER),
        )
        even_m_n = (M % BLOCK_SIZE_M == 0) and (N % (BLOCK_SIZE_N * NUM_ITER) == 0)

        gluon_dynamic_mxfp4_quant_kernel_gfx950[grid](
            x,
            x_fp4,
            blockscale_e8m0,
            *x.stride(),
            *x_fp4.stride(),
            *blockscale_e8m0.stride(),
            M=M,
            N=N,
            MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
            EVEN_M_N=even_m_n,
            NUM_ITER=NUM_ITER,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            NUM_STAGES=NUM_STAGES,
            num_warps=NUM_WARPS,
        )

    else:
        # for large N values
        if M <= 32:
            NUM_ITER = 1
            BLOCK_SIZE_M = triton.next_power_of_2(M)
            BLOCK_SIZE_N = 4096 // BLOCK_SIZE_M
            NUM_WARPS = 4
            NUM_STAGES = 1
        else:
            NUM_ITER = 2
            BLOCK_SIZE_M = 64
            BLOCK_SIZE_N = 64
            NUM_WARPS = 4
            NUM_STAGES = 2

            if N <= 16384:
                BLOCK_SIZE_M = 32
                BLOCK_SIZE_N = 256

        # for small N values
        if N <= 1024:
            NUM_ITER = 1
            NUM_STAGES = 1
            NUM_WARPS = 4
            BLOCK_SIZE_N = min(128, triton.next_power_of_2(N))
            # BLOCK_SIZE_N needs to be multiple of 32
            BLOCK_SIZE_N = max(32, BLOCK_SIZE_N)
            BLOCK_SIZE_M = min(32, triton.next_power_of_2(M))

        grid = (
            triton.cdiv(M, BLOCK_SIZE_M),
            triton.cdiv(N, BLOCK_SIZE_N * NUM_ITER),
        )
        even_m_n = (M % BLOCK_SIZE_M == 0) and (N % (BLOCK_SIZE_N * NUM_ITER) == 0)

        _dynamic_mxfp4_quant_kernel[grid](
            x,
            x_fp4,
            blockscale_e8m0,
            *x.stride(),
            *x_fp4.stride(),
            *blockscale_e8m0.stride(),
            M=M,
            N=N,
            philox_seed=philox_seed if philox_seed is not None else 0,
            philox_offset=philox_offset,
            MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
            EVEN_M_N=even_m_n,
            SCALING_MODE=_MXFP4_SCALING_MODES[scaling_mode],
            USE_SR=use_sr,
            NUM_ITER=NUM_ITER,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            NUM_STAGES=NUM_STAGES,
            num_warps=NUM_WARPS,
            waves_per_eu=0,
        )
    return (x_fp4, blockscale_e8m0)


def dynamic_mxfp4_quant_blockscale(
    x: torch.Tensor, scaling_mode: str = "even"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous 2-D input with one MXFP4 scale per 32x32 tile.

    Adjacent logical columns are packed into the low and high nibbles of each
    output byte. The packed payload is row-major with shape ``(M, N // 2)``;
    the raw E8M0 scale grid has shape ``(M // 32, N // 32)``.

    Args:
        x: Contiguous tensor with shape ``(M, N)`` and dtype ``bfloat16``
            or ``float32``. Both dimensions must be positive multiples of 32.
        scaling_mode: MX scale rounding mode. Only ``"even"`` is supported.

    Returns:
        A tuple of ``(x_fp4, blockscale_e8m0)``. Both tensors have dtype
        ``uint8`` and use canonical row-major layouts.
    """
    _LOGGER.info("DYNAMIC_MXFP4_QUANT_BLOCKSCALE: x=%s", tuple(x.shape))
    if x.dim() != 2:
        raise ValueError(f"x must be 2-D, got {x.dim()}-D")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(
            f"x must have dtype torch.bfloat16 or torch.float32, got {x.dtype}"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if scaling_mode != "even":
        raise ValueError(f"scaling_mode must be 'even', got {scaling_mode!r}")

    M, N = x.shape
    block_size = 32
    if M == 0 or N == 0:
        raise ValueError(f"x dimensions must be non-zero, got {tuple(x.shape)}")
    if M % block_size != 0 or N % block_size != 0:
        raise ValueError(
            f"x shape must be divisible by 32 in both dimensions, got {tuple(x.shape)}"
        )

    x_fp4 = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    blockscale_e8m0 = torch.empty(
        (M // block_size, N // block_size),
        dtype=torch.uint8,
        device=x.device,
    )

    # Each program owns one fixed 32x32 scale tile.
    grid = (M // block_size, N // block_size)
    _dynamic_mxfp4_quant_blockscale_kernel[grid](
        x,
        x_fp4,
        blockscale_e8m0,
        *x.stride(),
        *x_fp4.stride(),
        *blockscale_e8m0.stride(),
        BLOCK_SIZE=block_size,
    )

    return x_fp4, blockscale_e8m0


def dynamic_mxfp8_quant(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
    *,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-1x32 MXFP8 quantization (e8m0 scale + FP8 e4m3 values).

    Args:
        x: Input tensor (..., K). Typically bf16 or fp16. K % 32 == 0.
        scale: Pre-allocated scale tensor (M, K // 32) uint8. Optional.
        quant_dtype: FP8 dtype to cast quantized values to. On MI3xx
            torch.float8_e4m3fnuz is the canonical FP8 e4m3 type. torch.float8_e4m3fn
            is acceptable on hardware that supports it.
        backend: None picks the Gluon kernel where supported (gfx950 with bf16
            input, gfx1250 with bf16/fp16 input, quant_dtype=torch.float8_e4m3fn)
            and the Triton kernel elsewhere.
            "triton" or "gluon" forces that kernel; "gluon" raises RuntimeError
            where unsupported.

    Returns:
        Tuple of:
            y: FP8 tensor of shape x.shape.
            s: e8m0 (uint8) scale tensor of shape (..., K // 32).

    By default, gfx950 (bf16) and gfx1250 (bf16/fp16) with
    quant_dtype=torch.float8_e4m3fn use a Gluon kernel; other combinations use
    the plain Triton kernel.
    """
    assert x.dim() >= 2, f"x must be at least 2D, got {x.dim()}"
    orig_shape = x.shape
    K = orig_shape[-1]
    assert (
        K % _MXFP8_QUANT_BLOCK_SIZE == 0
    ), f"last dim K={K} must be a multiple of {_MXFP8_QUANT_BLOCK_SIZE}"

    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    Ns = K // _MXFP8_QUANT_BLOCK_SIZE  # number of scales per row

    y = torch.empty((M, K), dtype=quant_dtype, device=x.device)
    if scale is None:
        scale = torch.empty((M, Ns), dtype=torch.uint8, device=x.device)
    else:
        assert scale.shape == (M, Ns), f"scale shape {scale.shape} != ({M},{Ns})"
        assert scale.dtype == torch.uint8

    if arch_info.get_arch() in ("gfx1250", "gfx1250-strict") and _use_gluon(
        backend,
        x2d.dtype in (torch.bfloat16, torch.float16)
        and quant_dtype == torch.float8_e4m3fn,
        "gfx1250, bf16 or fp16 input and quant_dtype=torch.float8_e4m3fn",
    ):
        from aiter.ops.triton._gluon_kernels.gfx1250.quant.quant import (
            gluon_dynamic_mxfp8_quant_kernel_gfx1250,
        )

        cfg = get_quant_config("MXFP8", M=M, K=K)
        NUM_ITER = cfg["NUM_ITER"]
        BLOCK_SIZE_M = cfg["BLOCK_SIZE_M"]
        BLOCK_SIZE_N = cfg["BLOCK_SIZE_N"]
        NUM_WARPS = cfg["NUM_WARPS"]
        NUM_BUFFERS = cfg["NUM_BUFFERS"]

        # CTAs go round-robin over the 8 XCDs. With grid dim 0 a multiple of 8, all
        # CTAs of a row block run on one XCD, so no cache line of the scales is
        # written from two XCDs. CTAs past M exit. One row block stays as is.
        # 1024 < K <= 2048 and grid_m % 8 == 1 or 7 at grid_m >= 600: the CTAs of a
        # row run on adjacent XCDs and the split costs little; the padded grid was
        # 1-3% slower near a full wave (2400-2600 CTAs): no padding there.
        grid_m = triton.cdiv(M, BLOCK_SIZE_M)
        pad_m = grid_m > 1 and not (
            1024 < K <= 2048 and grid_m >= 600 and grid_m % 8 in (1, 7)
        )
        grid = (
            triton.cdiv(grid_m, 8) * 8 if pad_m else grid_m,
            triton.cdiv(K, BLOCK_SIZE_N * NUM_ITER),
        )

        gluon_dynamic_mxfp8_quant_kernel_gfx1250[grid](
            x2d,
            y,
            scale,
            *x2d.stride(),
            *y.stride(),
            *scale.stride(),
            M=M,
            N=K,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            NUM_ITER=NUM_ITER,
            MXFP8_QUANT_BLOCK_SIZE=_MXFP8_QUANT_BLOCK_SIZE,
            NUM_BUFFERS=NUM_BUFFERS,
            PAD_M=grid[0] != grid_m,
            num_warps=NUM_WARPS,
            waves_per_eu=cfg["waves_per_eu"],
        )
    elif _use_gluon(
        backend,
        arch_info.get_arch() == "gfx950"
        and x.dtype == torch.bfloat16
        and quant_dtype == torch.float8_e4m3fn
        and _has_scaled_downcast(),
        "gfx950, bf16 input, quant_dtype=torch.float8_e4m3fn and "
        "Triton gl.amd.cdna4.scaled_downcast",
    ):
        from aiter.ops.triton._gluon_kernels.gfx950.quant.quant import (
            gluon_dynamic_mxfp8_quant_kernel_gfx950,
        )

        cfg = get_quant_config("MXFP8", M=M, K=K)

        NUM_ITER = cfg["NUM_ITER"]
        BLOCK_SIZE_M = cfg["BLOCK_SIZE_M"]
        BLOCK_SIZE_N = cfg["BLOCK_SIZE_N"]
        NUM_WARPS = cfg["NUM_WARPS"]

        grid = (
            triton.cdiv(M, BLOCK_SIZE_M),
            triton.cdiv(K, BLOCK_SIZE_N * NUM_ITER),
        )

        gluon_dynamic_mxfp8_quant_kernel_gfx950[grid](
            x2d,
            y,
            scale,
            *x2d.stride(),
            *y.stride(),
            *scale.stride(),
            M=M,
            N=K,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            NUM_ITER=NUM_ITER,
            MXFP8_QUANT_BLOCK_SIZE=_MXFP8_QUANT_BLOCK_SIZE,
            num_warps=NUM_WARPS,
        )
    else:
        BLOCK_SIZE_N = triton.next_power_of_2(K)
        # Bound launch overhead on large token-head batches; the kernel loops rows by stride.
        NUM_PRGMS = min(M, 32768)
        grid = (NUM_PRGMS,)

        _dynamic_mxfp8_quant_kernel[grid](
            x2d,
            y,
            scale,
            M,
            K,
            x2d.stride(0),
            x2d.stride(1),
            y.stride(0),
            y.stride(1),
            scale.stride(0),
            scale.stride(1),
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            QUANT_BLOCK_SIZE=_MXFP8_QUANT_BLOCK_SIZE,
            NUM_PRGMS=NUM_PRGMS,
            LOG2_DTYPE_MAX=7 if quant_dtype == torch.float8_e4m3fnuz else 8,
        )

    y = y.view(*orig_shape[:-1], K)
    s = scale.view(*orig_shape[:-1], Ns)
    return y, s


def dynamic_mxfp8_quant_n32k4_mbn(
    o: torch.Tensor,
    quant_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-1x32 MXFP8 quant + n32k4 scale preshuffle for an mbn activation.

    Single Triton launch: quantizes ``o`` to FP8 e4m3 and writes the e8m0 scale
    *directly* in the [M//32, B, (K//32)*32] n32k4 layout consumed by the flydsl
    strided-batched a8w4 kernel (layout='mbn'). Replaces the
    ``dynamic_mxfp8_quant`` + transpose/permute/contiguous chain (3 uint8 copies)
    with zero post-quant copies.

    Args:
        o: [M(tokens), B(groups), K] bf16/fp16 activation, M-outer contiguous.
        quant_dtype: FP8 dtype for the payload.

    Returns:
        (a_fp8, a_scales):
          a_fp8   : [M, B, K] fp8 (mbn physical, M-outer)
          a_scales: [ceil(M/32), B, (K//32)*32] uint8 e8m0 (n32k4, pre-zeroed)
    """
    assert o.dim() == 3, f"expected [M,B,K], got {tuple(o.shape)}"
    M, B, K = o.shape
    assert (
        K % _MXFP8_QUANT_BLOCK_SIZE == 0
    ), f"K={K} must be a multiple of {_MXFP8_QUANT_BLOCK_SIZE}"

    R = M * B
    x2d = o.reshape(R, K).contiguous()  # row r = m*B + b (no copy if o contiguous)
    Ns = K // _MXFP8_QUANT_BLOCK_SIZE
    S_SUPER = Ns * 32  # bytes per (super, batch) e8m0 block

    y = torch.empty((R, K), dtype=quant_dtype, device=o.device)
    n_super = (M + 31) // 32
    # Pre-zeroed so padded rows (m >= M within the last super) stay benign.
    scale = torch.zeros((n_super, B, S_SUPER), dtype=torch.uint8, device=o.device)

    BLOCK_SIZE_N = triton.next_power_of_2(K)
    grid = (R,)
    _dynamic_mxfp8_quant_n32k4_mbn_kernel[grid](
        x2d,
        y,
        scale,
        R,
        K,
        B,
        x2d.stride(0),
        x2d.stride(1),
        y.stride(0),
        y.stride(1),
        S_SUPER,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        QUANT_BLOCK_SIZE=_MXFP8_QUANT_BLOCK_SIZE,
        NUM_PRGMS=R,
    )

    return y.view(M, B, K), scale


def fp8_legacy_to_mxfp8(
    x_fnuz: torch.Tensor,
    x_scale_fp32: torch.Tensor,
    y_fn: torch.Tensor | None = None,
    y_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Transcode (FP8 e4m3fnuz, fp32 1x128 scale) -> (FP8 e4m3fn, e8m0 1x32 scale)
    in a single Triton launch. Replaces the Python dequant+requant cascade
    used when MXFP8 path receives legacy-formatted (FP8 + fp32 1x128) inputs.

    Args:
        x_fnuz: FP8 e4m3fnuz tensor of shape (M, N), N % 32 == 0.
        x_scale_fp32: fp32 scale of shape (M, N // 128).
        y_fn: optional preallocated output FP8 e4m3fn tensor.
        y_scale: optional preallocated uint8 e8m0 scale tensor.

    Returns:
        y_fn (M, N) fp8 e4m3fn, y_scale (M, N // 32) uint8 e8m0.
    """
    assert x_fnuz.dim() == 2, f"x must be 2D, got {x_fnuz.dim()}"
    M, N = x_fnuz.shape
    assert N % _MXFP8_QUANT_BLOCK_SIZE == 0
    assert N % _MXFP8_LEGACY_BLOCK_SIZE == 0
    assert x_scale_fp32.shape == (
        M,
        N // _MXFP8_LEGACY_BLOCK_SIZE,
    ), f"x_scale_fp32 shape {x_scale_fp32.shape} != ({M},{N // _MXFP8_LEGACY_BLOCK_SIZE})"

    Ns = N // _MXFP8_QUANT_BLOCK_SIZE
    if y_fn is None:
        y_fn = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x_fnuz.device)
    if y_scale is None:
        y_scale = torch.empty((M, Ns), dtype=torch.uint8, device=x_fnuz.device)

    BLOCK_SIZE_M = 1
    grid = (triton.cdiv(M, BLOCK_SIZE_M), Ns)

    _fp8_legacy_to_mxfp8_kernel[grid](
        x_fnuz,
        x_scale_fp32,
        y_fn,
        y_scale,
        M,
        N,
        x_fnuz.stride(0),
        x_fnuz.stride(1),
        x_scale_fp32.stride(0),
        x_scale_fp32.stride(1),
        y_fn.stride(0),
        y_fn.stride(1),
        y_scale.stride(0),
        y_scale.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        QUANT_BLOCK_SIZE=_MXFP8_QUANT_BLOCK_SIZE,
        LEGACY_BLOCK_SIZE=_MXFP8_LEGACY_BLOCK_SIZE,
    )

    return y_fn, y_scale


def dynamic_nvfp4_quant(
    x: torch.Tensor,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a tensor to MX FP4 format.

    Args:
        x: The input tensor, typically fp16 or bf16.
    Returns:
        A tuple of (x_fp4, blockscale_e4m3).
    """
    _LOGGER.info("DYNAMIC_NVFP4_QUANT: x=%s", tuple(x.shape))
    # Assume x is 2D-Tensor for now
    M, N = x.shape

    assert (N // 2) % 2 == 0

    # This is fixed by spec for MXFP4. Do not tune this.
    NVFP4_QUANT_BLOCK_SIZE = 16
    x_fp4 = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    blockscale_e4m3 = torch.empty(
        ((N + NVFP4_QUANT_BLOCK_SIZE - 1) // NVFP4_QUANT_BLOCK_SIZE, M),
        dtype=e4m3_dtype,
        device=x.device,
    ).T

    # for large N values
    if M <= 32:
        NUM_ITER = 1
        BLOCK_SIZE_M = triton.next_power_of_2(M)
        BLOCK_SIZE_N = 32
        NUM_WARPS = 1
        NUM_STAGES = 1
    else:
        NUM_ITER = 4
        BLOCK_SIZE_M = 64
        BLOCK_SIZE_N = 64
        NUM_WARPS = 4
        NUM_STAGES = 2

        if N <= 16384:
            BLOCK_SIZE_M = 32
            BLOCK_SIZE_N = 128

    # for small N values
    if N <= 1024:
        NUM_ITER = 1
        NUM_STAGES = 1
        NUM_WARPS = 4
        BLOCK_SIZE_N = min(256, triton.next_power_of_2(N))
        # BLOCK_SIZE_N needs to be multiple of 32
        BLOCK_SIZE_N = max(32, BLOCK_SIZE_N)
        BLOCK_SIZE_M = min(8, triton.next_power_of_2(M))

    grid = (
        triton.cdiv(M, BLOCK_SIZE_M),
        triton.cdiv(N, BLOCK_SIZE_N * NUM_ITER),
    )

    _dynamic_nvfp4_quant_kernel[grid](
        x,
        x_fp4,
        blockscale_e4m3,
        *x.stride(),
        *x_fp4.stride(),
        *blockscale_e4m3.stride(),
        M=M,
        N=N,
        NVFP4_QUANT_BLOCK_SIZE=NVFP4_QUANT_BLOCK_SIZE,
        NUM_ITER=NUM_ITER,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        NUM_STAGES=NUM_STAGES,
        num_warps=NUM_WARPS,
        waves_per_eu=0,
    )

    return x_fp4, blockscale_e4m3
