# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.normalization.rmsnorm import (
    _gluon_rms_norm_kernel,
)
from aiter.ops.triton._triton_kernels.common.activation import _get_activation_from_str
from aiter.ops.triton._triton_kernels.normalization.rmsnorm import (
    _fused_add_rmsnorm_kernel,
    _quant_fused_add_rmsnorm_kernel,
    _quant_rms_norm_kernel,
    _rms_norm_kernel,
    _rmsnorm_bwd_dg_reduce_triton,
    _rmsnorm_bwd_kernel_large_m_small_n,
    _rmsnorm_bwd_triton,
    _rmsnorm_kernel_large_m_small_n,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)
from aiter.ops.triton.utils.device_info import get_num_sms
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.normalization_config_utils import get_normalization_config
from aiter.ops.triton.utils.types import get_dtype_max

_LOGGER = AiterTritonLogger()


def num_programs(x):
    # Previously used for both forward and backward operators, now backward only
    return min(x.shape[0], get_num_sms())


def block_size(x):
    n_pow2 = triton.next_power_of_2(x.shape[1])
    cap = 65536 // x.element_size()
    if get_arch() == "gfx950":
        # Cap blocked path at 8192 (fastest) to avoid severe VGPR spilling
        blocked_max_block_size = 8192
        if n_pow2 > cap:
            # blocked; still < the row, so use_blocked() holds
            return blocked_max_block_size
        return n_pow2
    else:
        # Previous block size selection
        # TODO: retune to account for updated compiler
        return min(cap, n_pow2)


def use_blocked(x):
    return x.shape[1] > block_size(x)


def dg_tmp_rows(x):
    return x.shape[0] if use_blocked(x) else num_programs(x)


def num_programs_fwd(x):
    # Replaces num_programs() for the forward operators on gfx950, and falls back
    # to num_programs() for other architectures
    if get_arch() == "gfx950":
        # num_programs() caps the grid at one workgroup per CU, so oversubscribe
        fwd_program_oversub = 4
        fwd_oversub_max_block_size = 8192
        # except large blocks
        if block_size(x) > fwd_oversub_max_block_size:
            return num_programs(x)
        return min(x.shape[0], get_num_sms() * fwd_program_oversub)
    else:
        # TODO: retune to account for updated compiler
        return num_programs(x)


def num_warps_fused_add_quant(blk_size):
    # Triton replicates a row narrower than the workgroup across warps: each
    # replica loads it, but only one stores residual_out, which may alias input
    # or residual_in. Launch fewer than the default 4 warps for such a row.
    warp_size = 64 if get_arch().startswith("gfx9") else 32
    return max(1, min(4, blk_size // warp_size))


def _use_gluon_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    # TDM needs a unit inner stride, 16B-aligned base and row pitch, and a
    # contiguous weight; rows wider than the non-blocked cap stay on Triton.
    # No Gluon config is shipped for gfx1250-strict.
    # data_ptr() checks cannot be traced, so compiled graphs use Triton.
    if get_arch() != "gfx1250" or torch.compiler.is_compiling():
        return False
    es = x.element_size()
    return (
        x.stride(1) == 1
        and (x.stride(0) * es) % 16 == 0
        and x.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and triton.next_power_of_2(x.shape[1]) * es <= 65536
    )


def _rmsnorm_forward_gluon(x: torch.Tensor, weight: torch.Tensor, epsilon: float):
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    rsigma = torch.empty((n_rows,), dtype=torch.float32, device=x.device)

    block_n = triton.next_power_of_2(n_cols)
    config = select_leq_config(
        load_config_json(
            f"{resolve_config_dir('normalization', 'RMSNORM', backend='gluon')}/DEFAULT.json"
        ),
        block_n,
    )
    # Keep one 16B vector per lane per warp from exceeding the row.
    max_warps = max(1, block_n // (16 // x.element_size() * 32))
    num_warps = min(config["num_warps"], max_warps)
    grid = (min(n_rows, get_num_sms() * config["PROGRAMS_PER_CU"]),)
    _gluon_rms_norm_kernel[grid](
        x,
        y,
        weight,
        rsigma,
        epsilon,
        n_rows,
        n_cols,
        x.stride(0),
        y.stride(0),
        BLOCK_SIZE_N=block_n,
        NUM_BUFFERS=config["NUM_BUFFERS"],
        num_warps=num_warps,
    )
    return y, rsigma


def _rmsnorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    bias_in: torch.Tensor | None = None,
    activation: str | None = None,
):

    if bias_in is None and activation is None and _use_gluon_rmsnorm(x, weight):
        return _rmsnorm_forward_gluon(x, weight, epsilon)

    n_rows, n_cols = x.shape

    y = torch.empty_like(x)
    rsigma = torch.empty((n_rows,), dtype=torch.float32, device=x.device)

    blk_size = block_size(x)
    USE_BLOCKED = use_blocked(x)
    num_prgms = num_programs_fwd(x)

    grid = lambda meta: (num_prgms,)
    _rms_norm_kernel[grid](
        x,
        y,
        weight,
        rsigma,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        epsilon,
        blk_size,
        USE_BLOCKED,
        bias_in,
        HAS_BIAS=bias_in is not None,
        activation=(
            _get_activation_from_str(activation) if activation is not None else None
        ),
        USE_ACTIVATION=activation is not None,
    )

    return y, rsigma


def _rmsnorm_forward_with_add(
    out: torch.Tensor,
    x: torch.Tensor,
    residual_in: torch.Tensor,
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    rsigma: torch.Tensor,
    epsilon: float,
):

    n_rows, n_cols = x.shape

    blk_size = block_size(x)
    USE_BLOCKED = use_blocked(x)
    num_prgms = num_programs_fwd(x)

    grid = lambda meta: (num_prgms,)
    _fused_add_rmsnorm_kernel[grid](
        x,
        out,
        residual_in,
        residual_out,
        weight,
        rsigma,
        x.stride(0),
        out.stride(0),
        residual_in.stride(0),
        residual_out.stride(0),
        n_rows,
        n_cols,
        epsilon,
        blk_size,
        USE_BLOCKED,
    )


def _rmsnorm_backward(dz, x, gamma, rsigma):
    dz_ = dz.contiguous()
    x_ = x.contiguous()
    gamma_ = gamma.contiguous()
    rsigma_ = rsigma.contiguous()

    dx = torch.empty_like(x_)
    dgamma = torch.empty_like(gamma_)

    M, N = x_.shape

    if _should_use_large_m_small_n(M, N, backward=True):
        # Row-parallel tiling for large-M / small-N (q/k per-head norm). Avoids
        # the generic kernel's get_num_sms()-capped grid that serializes rows.
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = max(min(16384 // BLOCK_N, 32), 8)
        num_prgms = triton.cdiv(M, BLOCK_M)
        dg_tmp = torch.empty(num_prgms, N, device=x_.device, dtype=torch.float32)
        _cfg = get_normalization_config("rmsnorm_large_m_small_n", get_arch())
        _rmsnorm_bwd_kernel_large_m_small_n[(num_prgms,)](
            dz_,
            x_,
            gamma_,
            rsigma_,
            dx,
            dg_tmp,
            x_.stride(0),
            dz_.stride(0),
            M,
            N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            NUM_WARPS=_cfg["num_warps"],
            NUM_STAGES=_cfg["num_stages"],
            num_warps=_cfg["num_warps"],
            num_stages=_cfg["num_stages"],
        )
        grid_reduce = lambda meta: [triton.cdiv(N, meta["BLOCK_SIZE_N"])]
        _rmsnorm_bwd_dg_reduce_triton[grid_reduce](
            dg_tmp,
            dgamma,
            dg_tmp.stride(0),
            dg_tmp.shape[0],
            dg_tmp.shape[1],
            BLOCK_SIZE_M=128,
            BLOCK_SIZE_N=64,
        )
        return dx, dgamma

    blk_size = block_size(x_)
    USE_BLOCKED = use_blocked(x_)
    NUM_PRGMS = num_programs(x_)
    need_reduction = N > 1

    dg_tmp = (
        torch.empty(
            dg_tmp_rows(x_),
            N,
            device=x_.device,
            dtype=torch.float32,
            requires_grad=False,
        )
        if need_reduction
        else None
    )

    grid_bwd = lambda meta: (NUM_PRGMS,)
    _rmsnorm_bwd_triton[grid_bwd](
        dz_,
        x_,
        gamma_,
        rsigma_,
        dx,
        dg_tmp if need_reduction else dgamma,
        x_.stride(0),
        dz_.stride(0),
        M,
        N,
        blk_size,
        USE_BLOCKED,
        NUM_PRGMS,
        num_warps=8,
    )

    if need_reduction:
        grid_reduce = lambda meta: [triton.cdiv(N, meta["BLOCK_SIZE_N"])]
        # Widening the workgroup helps on gfx950. Left at default otherwise
        dg_reduce_kwargs = {"num_warps": 8} if get_arch() == "gfx950" else {}
        _rmsnorm_bwd_dg_reduce_triton[grid_reduce](
            dg_tmp,
            dgamma,
            dg_tmp.stride(0),
            dg_tmp.shape[0],
            dg_tmp.shape[1],
            BLOCK_SIZE_M=128,
            BLOCK_SIZE_N=64,
            **dg_reduce_kwargs,
        )

    return dx, dgamma


def _should_use_large_m_small_n(M: int, N: int, backward: bool = False) -> bool:
    """Return True when the large-M/small-N tiled kernel should be used.

    Forward and backward have different crossover points: the backward kernel
    produces ceil(M/BLOCK_M) partial dgamma rows that must be reduced, so its
    net benefit shrinks as N grows.  Benchmarks on MI308X (M=16384, bf16):

      N=128  → fwd 13.6×, bwd 5.1×   N=512  → fwd 7.8×, bwd 3.0×
      N=1024 → fwd 5.0×,  bwd 1.2×   N=1280 → fwd 2.6×, bwd ~1×

    Forward benefit persists to N≈2048; backward benefit drops below noise at
    N>1024, so separate thresholds avoid a regression for larger N.
    """
    if not (M > 8192):
        return False
    return N <= 1024 if backward else N <= 2048


def rmsnorm_forward_inference(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    bias_in: torch.Tensor | None = None,
    activation: str | None = None,
):
    assert x.ndim == 2 and weight.ndim == 1 and x.shape[1] == weight.shape[0]
    assert bias_in is None or bias_in.shape == (
        x.shape[1],
    ), f"bias_in must be ({x.shape[1]},), got {tuple(bias_in.shape)}"
    # Resolve the name first, so that an unknown name raises KeyError for all M.
    if activation is not None:
        _get_activation_from_str(activation)
    x = x.contiguous()
    weight = weight.contiguous()
    assert bias_in is None or bias_in.is_contiguous(), "bias_in must be contiguous"
    M, N = x.shape

    if _should_use_large_m_small_n(M, N):
        return _rmsnorm_forward_large_m_small_n(
            x,
            weight,
            eps,
            return_rsigma=False,
            bias_in=bias_in,
            activation=activation,
        )
    else:
        y, _ = _rmsnorm_forward(
            x, weight, eps, bias_in, activation
        )  # always returns rsigma, but we discard it
        return y


class _RMSNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, epsilon, is_grad_enabled):

        is_grad = is_grad_enabled and any(
            tensor.requires_grad for tensor in [x, weight]
        )
        # The kernels read each row with a unit column stride; a row stride
        # (e.g. a slice of a wider tensor) needs no copy.
        if x.stride(1) != 1:
            x = x.contiguous()
        M, N = x.shape
        if _should_use_large_m_small_n(M, N):
            out = _rmsnorm_forward_large_m_small_n(
                x, weight, epsilon, return_rsigma=is_grad
            )
            if is_grad:
                y, rsigma = out
            else:
                y = out
                rsigma = None
        else:
            y, rsigma = _rmsnorm_forward(x, weight, epsilon)

        if is_grad:
            ctx.save_for_backward(x, weight, rsigma)

        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, rsigma = ctx.saved_tensors

        dx, dg = _rmsnorm_backward(grad_output, x, weight, rsigma)

        return dx, dg, None, None


class _RMSNorm2dFwdWithAdd(torch.autograd.Function):

    @staticmethod
    def forward(ctx, y, x, res_in, res_out, weight, epsilon, is_grad_enabled):

        is_grad = is_grad_enabled and any(
            tensor.requires_grad for tensor in [x, weight]
        )

        M = x.shape[0]
        rsigma = torch.empty((M,), dtype=torch.float32, device=x.device)

        _rmsnorm_forward_with_add(y, x, res_in, res_out, weight, rsigma, epsilon)

        if is_grad:
            ctx.save_for_backward(res_out, weight, rsigma)

        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, rsigma = ctx.saved_tensors

        dx, dg = _rmsnorm_backward(grad_output, x, weight, rsigma)

        return None, dx, None, None, dg, None, None


def rms_norm(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    bias_in: torch.Tensor | None = None,
    activation: str | None = None,
):
    """
    Applies Root Mean Square Layer Normalization over a mini-batch of inputs.

        output = act(rmsnorm(input + bias_in) * weight)

    Key parameters:
    - Input: The input tensor to be normalized with shape (M, N). An input whose
      column stride is not 1 is copied to a contiguous tensor first.
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.
    - Bias_in: Optional tensor with shape (N, ). The kernel adds it to each row
      of the input before the norm, for example the bias of the convolution
      that makes the input.
    - Activation: Optional activation after the weight, for example "silu".
      The names are the names of _triton_kernels/common/activation.py. An
      unknown name raises KeyError.

    A channels-last (B, C, *) tensor is a set of rows of C channels. Give its
    (B * prod(*), C) view as input, for example
    x.permute(0, 2, 3, 1).reshape(-1, C) for a 4-D tensor.

    The sum, the norm and the activation are in fp32. The output is rounded to
    the input dtype once, after the activation. With bias_in or activation, the
    call has no backward: it raises ValueError when autograd needs a gradient.

    Returns:
    - Output: The output tensor with shape (M, N).
    """
    _LOGGER.info(
        "RMSNORM: input=%s weight=%s bias_in=%s act=%s",
        tuple(input.shape),
        tuple(weight.shape),
        None if bias_in is None else tuple(bias_in.shape),
        activation,
    )
    if bias_in is None and activation is None:
        return _RMSNorm.apply(input, weight, epsilon, torch.is_grad_enabled())
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (input, weight, bias_in)
    ):
        raise ValueError("rms_norm with bias_in or activation has no backward")
    return rmsnorm_forward_inference(input, weight, epsilon, bias_in, activation)


def rmsnorm2d_fwd_with_add(
    out: torch.Tensor,
    input: torch.Tensor,
    residual_in: torch.Tensor,
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
):
    """
    Performs an addition between two inputs and then applies Root Mean Square Layer Normalization over
    the addition result.

    Key parameters:
    - Out: The tensor where the output will be stored with shape (M, N).
    - Input: The input tensor to be normalized with shape (M, N).
    - Residual_in: The tensor to be added to the Input tensor with shape (M, N).
    - Residual_out: The tensor in which the addition result will be stored with shape (M, N).
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.

    Returns:
    - Output: The output tensor with shape (M, N).
    """
    _LOGGER.info(
        "RMSNORM_2D_FWD_ADD: input=%s weight=%s residual_in=%s  ",
        tuple(input.shape),
        tuple(weight.shape),
        tuple(residual_in.shape),
    )
    return _RMSNorm2dFwdWithAdd.apply(
        out, input, residual_in, residual_out, weight, epsilon, torch.is_grad_enabled()
    )


def rmsnorm2d_fwd_with_smoothquant(
    out: torch.Tensor,
    input: torch.Tensor,
    xscale: torch.Tensor,
    yscale: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
):
    """
    Applies Root Mean Square Layer Normalization over a mini-batch of inputs and quantizes the result.

    Key parameters:
    - Out: The tensor where the output will be stored with shape (M, N).
    - Input: The input tensor to be normalized with shape (M, N).
    - Xscale: The tensor to be multiplied by the RMSNorm output, with shape (N, ).
    - Yscale: The tensor where the scale for each row will be stored with shape (M, ).
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.
    """
    _LOGGER.info(
        "RMSNORM_2D_FWD_SMOOTHQUANT: input=%s weight=%s xscale=%s yscale=%s  ",
        tuple(input.shape),
        tuple(weight.shape),
        tuple(xscale.shape),
        tuple(yscale.shape),
    )
    n_rows, n_cols = input.shape

    blk_size = block_size(input)
    USE_BLOCKED = use_blocked(input)
    num_prgms = num_programs_fwd(input)

    IS_SMOOTH = True
    DTYPE_MAX = get_dtype_max(out.dtype)

    scale_ub = None
    out_rmsnorm = None
    CLAMP_MAX = False
    clamp_out = False
    dump_rms_norm = False

    # Auxiliary tensor to store the RMSNorm output as fp32 before applying the quantization when using the blocked approach
    aux = None
    if USE_BLOCKED:
        aux = torch.empty(n_rows, n_cols, dtype=torch.float32, device=input.device)

    grid = lambda meta: (num_prgms,)
    _quant_rms_norm_kernel[grid](
        input,
        out,
        xscale,
        yscale,
        weight,
        aux,
        input.stride(0),
        out.stride(0),
        aux.stride(0) if USE_BLOCKED else None,
        n_rows,
        n_cols,
        epsilon,
        scale_ub,
        out_rmsnorm,
        DTYPE_MAX,
        IS_SMOOTH,
        CLAMP_MAX,
        clamp_out,
        dump_rms_norm,
        blk_size,
        USE_BLOCKED,
    )


def rmsnorm2d_fwd_with_dynamicquant(
    out: torch.Tensor,
    input: torch.Tensor,
    yscale: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    scale_ub: torch.Tensor | None = None,
    clamp_out: bool = False,
    dump_rms_norm: bool = False,
):
    """
    Applies Root Mean Square Layer Normalization over a mini-batch of inputs and quantizes the result.

    Key parameters:
    - Out: The tensor where the output will be stored with shape (M, N).
    - Input: The input tensor to be normalized with shape (M, N).
    - Yscale: The tensor where the scale for each row will be stored with shape (M, ).
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.
    """
    _LOGGER.info(
        "RMSNORM_2D_FWD_DYNAMICQUANT: input=%s weight=%s yscale=%s  ",
        tuple(input.shape),
        tuple(weight.shape),
        tuple(yscale.shape),
    )
    n_rows, n_cols = input.shape

    blk_size = block_size(input)
    USE_BLOCKED = use_blocked(input)
    num_prgms = num_programs_fwd(input)

    xscale = None
    IS_SMOOTH = False
    DTYPE_MAX = get_dtype_max(out.dtype)
    CLAMP_MAX = scale_ub is not None

    out_rms_norm = None
    if dump_rms_norm:
        out_rms_norm = torch.empty_like(input)

    # Auxiliary tensor to store the RMSNorm output as fp32 before applying the quantization when using the blocked approach
    aux = None
    if USE_BLOCKED:
        aux = torch.empty(n_rows, n_cols, dtype=torch.float32, device=input.device)

    grid = lambda meta: (num_prgms,)
    _quant_rms_norm_kernel[grid](
        input,
        out,
        xscale,
        yscale,
        weight,
        aux,
        input.stride(0),
        out.stride(0),
        aux.stride(0) if USE_BLOCKED else None,
        n_rows,
        n_cols,
        epsilon,
        scale_ub,
        out_rms_norm,
        DTYPE_MAX,
        IS_SMOOTH,
        CLAMP_MAX,
        clamp_out,
        dump_rms_norm,
        blk_size,
        USE_BLOCKED,
    )

    return out_rms_norm


def rmsnorm2d_fwd_with_add_smoothquant(
    out: torch.Tensor,
    input: torch.Tensor,
    residual_in: torch.Tensor,
    residual_out: torch.Tensor,
    xscale: torch.Tensor,
    yscale: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
):
    """
    Performs an addition between two inputs and then applies Root Mean Square Layer Normalization over
    the addition result followed by a quantization.

    Key parameters:
    - Out: The tensor where the output will be stored with shape (M, N).
    - Input: The input tensor to be normalized with shape (M, N).
    - Residual_in: The tensor to be added to the Input tensor with shape (M, N).
    - Residual_out: The tensor in which the addition result will be stored with shape (M, N).
    - Xscale: The tensor to be multiplied by the RMSNorm output, with shape (N, ).
    - Yscale: The tensor where the scale for each row will be stored with shape (M, ).
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.
    """
    _LOGGER.info(
        "RMSNORM_2D_FWD_ADD_SMOOTHQUANT: input=%s weight=%s residual_in=%s xscale=%s yscale=%s  ",
        tuple(input.shape),
        tuple(weight.shape),
        tuple(residual_in.shape),
        tuple(xscale.shape),
        tuple(yscale.shape),
    )
    n_rows, n_cols = input.shape

    blk_size = block_size(input)
    USE_BLOCKED = use_blocked(input)
    num_prgms = num_programs_fwd(input)

    IS_SMOOTH = True
    DTYPE_MAX = get_dtype_max(out.dtype)

    # Auxiliary tensor to store the RMSNorm output as fp32 before applying the quantization when using the blocked approach
    aux = None
    if USE_BLOCKED:
        aux = torch.empty(n_rows, n_cols, dtype=torch.float32, device=input.device)

    grid = lambda meta: (num_prgms,)
    _quant_fused_add_rmsnorm_kernel[grid](
        input,
        out,
        residual_in,
        residual_out,
        xscale,
        yscale,
        weight,
        aux,
        input.stride(0),
        out.stride(0),
        aux.stride(0) if USE_BLOCKED else None,
        residual_in.stride(0),
        residual_out.stride(0),
        n_rows,
        n_cols,
        epsilon,
        DTYPE_MAX,
        IS_SMOOTH,
        blk_size,
        USE_BLOCKED,
        num_warps=num_warps_fused_add_quant(blk_size),
    )


def rmsnorm2d_fwd_with_add_dynamicquant(
    out: torch.Tensor,
    input: torch.Tensor,
    residual_in: torch.Tensor,
    residual_out: torch.Tensor,
    yscale: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
):
    """
    Performs an addition between two inputs and then applies Root Mean Square Layer Normalization over
    the addition result followed by a quantization.

    Key parameters:
    - Out: The tensor where the output will be stored with shape (M, N).
    - Input: The input tensor to be normalized with shape (M, N).
    - Residual_in: The tensor to be added to the Input tensor with shape (M, N).
    - Residual_out: The tensor in which the addition result will be stored with shape (M, N).
    - Yscale: The tensor where the scale for each row will be stored with shape (M, ).
    - Weight: The learnable weights tensor with shape (N, ).
    - Epsilon: A value added to the denominator for numerical stability.
    """
    _LOGGER.info(
        "RMSNORM_2D_FWD_ADD_DYNAMICQUANT: input=%s weight=%s residual_in=%s yscale=%s  ",
        input.shape,
        weight.shape,
        residual_in.shape,
        yscale.shape,
    )
    n_rows, n_cols = input.shape

    blk_size = block_size(input)
    USE_BLOCKED = use_blocked(input)
    num_prgms = num_programs_fwd(input)

    xscale = None
    IS_SMOOTH = False
    DTYPE_MAX = get_dtype_max(out.dtype)

    # Auxiliary tensor to store the RMSNorm output as fp32 before applying the quantization when using the blocked approach
    aux = None
    if USE_BLOCKED:
        aux = torch.empty(n_rows, n_cols, dtype=torch.float32, device=input.device)

    grid = lambda meta: (num_prgms,)
    _quant_fused_add_rmsnorm_kernel[grid](
        input,
        out,
        residual_in,
        residual_out,
        xscale,
        yscale,
        weight,
        aux,
        input.stride(0),
        out.stride(0),
        aux.stride(0) if USE_BLOCKED else None,
        residual_in.stride(0),
        residual_out.stride(0),
        n_rows,
        n_cols,
        epsilon,
        DTYPE_MAX,
        IS_SMOOTH,
        blk_size,
        USE_BLOCKED,
        num_warps=num_warps_fused_add_quant(blk_size),
    )


def _rmsnorm_forward_large_m_small_n(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    return_rsigma: bool = False,
    bias_in: torch.Tensor | None = None,
    activation: str | None = None,
):
    assert x.ndim == 2 and weight.ndim == 1 and x.shape[1] == weight.shape[0]
    x, weight = x.contiguous(), weight.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    rsigma = (
        torch.empty(M, dtype=torch.float32, device=x.device) if return_rsigma else None
    )

    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_M = min(16384 // BLOCK_N, 32)
    BLOCK_M = max(BLOCK_M, 8)

    _cfg = get_normalization_config("rmsnorm_large_m_small_n", get_arch())
    grid = (triton.cdiv(M, BLOCK_M),)
    _rmsnorm_kernel_large_m_small_n[grid](
        x,
        y,
        weight,
        rsigma,
        M,
        N,
        eps,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NUM_WARPS=_cfg["num_warps"],
        NUM_STAGES=_cfg["num_stages"],
        num_warps=_cfg["num_warps"],
        num_stages=_cfg["num_stages"],
        B=bias_in,
        HAS_BIAS=bias_in is not None,
        activation=(
            _get_activation_from_str(activation) if activation is not None else None
        ),
        USE_ACTIVATION=activation is not None,
    )
    return (y, rsigma) if return_rsigma else y
