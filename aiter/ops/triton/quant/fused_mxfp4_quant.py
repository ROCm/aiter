from typing import Literal

import torch
import triton
import triton.language as tl

from aiter.ops.triton._gluon_kernels.gfx1250.quant.fused_mxfp4_quant import (
    _gluon_fused_dynamic_mxfp4_quant_moe_sort_kernel,
    _gluon_fused_reduce_rms_mxfp4_quant_kernel,
    _gluon_fused_rms_mxfp4_quant_kernel,
)
from aiter.ops.triton._triton_kernels.common.activation import (
    _get_activation_from_str,
)
from aiter.ops.triton._triton_kernels.quant.fused_mxfp4_quant import (
    _fused_dynamic_mxfp4_quant_moe_sort_kernel,
    _fused_flatten_mxfp4_quant,
    _fused_reduce_act_mul_and_dynamic_mxfp4_quant_kernel,
    _fused_reduce_rms_mxfp4_quant_kernel,
    _fused_rms_gated_mxfp4_quant_kernel,
    _fused_rms_mxfp4_quant_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.utility import dtypes

_LOGGER = AiterTritonLogger()


def fused_rms_mxfp4_quant(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None = None,
    x2_weight: torch.Tensor | None = None,
    x2_epsilon: float = 0.0,
    res1: torch.Tensor | None = None,
    shuffle: bool | None = False,
    scale_shuffle_padding: bool | None = False,
    output_unquantized_inp1=False,
    inargs: str = "auto",
    transpose_scale: bool = False,
):
    """
    This op contains several steps:
        1. if res1 is not None, x1 = x1 + res1, and store x1 to out_res1
        2. perform RMS norm along the last dimenion for x1
        3. if x2 is not None, perform RMS norm along the last dimenion for x2
        4. perform mxfp4 quantization for x1 only

    Key parameters:
    - x: Matrix X with shape (M, N1, N2).
    - transpose_scale: If True, out1_bs is returned column-major (strides (1, M)),
      the same layout dynamic_mxfp4_quant returns. Values are unchanged. Not
      supported together with shuffle / scale_shuffle_padding.

    Returns:
    - out1_fp4: The output matrix with shape (M, N1 // 2).
    - out1_bs: The output matrix with shape (M, cdiv(N1, MXFP4_QUANT_BLOCK_SIZE)).
    - out2: The output matrix with shape (M, N2).
    - out_res1: The output matrix with shape (M, N1).

        always returns (out1_fp4, out1_bs), out1, out2, out_res1
    """
    _LOGGER.info("FUSED_RMS_MXFP4_QUANT: inp1=%s", tuple(x1.shape))

    MXFP4_QUANT_BLOCK_SIZE = 32
    M, N1 = x1.shape
    BLOCK_SIZE_N = max(triton.next_power_of_2(N1), MXFP4_QUANT_BLOCK_SIZE)
    BLOCK_SIZE_N2 = 1
    if x2 is not None:
        N2 = x2.shape[1]
        BLOCK_SIZE_N2 = triton.next_power_of_2(N2)
    else:
        N2 = 0
    # as we merge 2 fp4s to 1 uint8
    assert N1 % 2 == 0
    BLOCK_SIZE_M = 1

    BLOCK_SIZE_N = max(BLOCK_SIZE_N, MXFP4_QUANT_BLOCK_SIZE)
    out1_fp4 = torch.empty((M, N1 // 2), dtype=torch.uint8, device=x1.device)
    SCALE_N_valid = triton.cdiv(N1, MXFP4_QUANT_BLOCK_SIZE)
    use_scale_shuffle_padding = shuffle or scale_shuffle_padding
    if use_scale_shuffle_padding:
        SCALE_M = triton.cdiv(M, 256) * 256
        SCALE_N = triton.cdiv(SCALE_N_valid, 8) * 8
        # BLOCK_SIZE_M = triton.cdiv(BLOCK_SIZE_M, 32) * 32
        BLOCK_SIZE_N = triton.cdiv(BLOCK_SIZE_N, 32) * 32
    else:
        SCALE_M = M
        SCALE_N = SCALE_N_valid
    if transpose_scale:
        assert (
            not use_scale_shuffle_padding
        ), "transpose_scale is not supported with shuffle / scale_shuffle_padding"
        # the kernel stores through the strides it is given, so a transposed
        # view is enough to get the column-major layout
        out1_bs = torch.empty(
            (SCALE_N, SCALE_M),
            dtype=torch.uint8,
            device=x1.device,
        ).T
    else:
        out1_bs = torch.empty(
            (SCALE_M, SCALE_N),
            dtype=torch.uint8,
            device=x1.device,
        )

    out1 = None
    out1_stride_m = 0
    if output_unquantized_inp1:
        out1 = torch.empty((M, N1), dtype=x1.dtype, device=x1.device)
        out1_stride_m = out1.stride(0)

    out_res1 = None
    res1_stride_m = 0
    out_res1_stride_m = 0
    if res1 is not None:
        out_res1 = torch.empty((M, N1), dtype=x1.dtype, device=x1.device)
        res1_stride_m = res1.stride(0)
        out_res1_stride_m = out_res1.stride(0)

    out2 = None
    out2_stride_m = 0
    x2_stride_m = 0
    if x2 is not None:
        out2 = torch.empty((M, N2), dtype=x1.dtype, device=x1.device)
        x2_stride_m = x2.stride(0)
        out2_stride_m = out2.stride(0)

    # checks args for either gluon, triton, or auto. auto will check for gfx1250 hardware and set to gluon if it exists, otherwise defaults to triton
    if inargs == "auto":
        use_gluon = get_arch() in ("gfx1250", "gfx1250-strict")
    elif inargs == "gluon":
        if get_arch() not in ("gfx1250", "gfx1250-strict"):
            raise RuntimeError("Gluon kernel only supported on gfx1250 hardware")
        use_gluon = True
    elif inargs == "triton":
        use_gluon = False
    else:
        raise ValueError(
            f"Invalid argument: {inargs}. Choose from auto, gluon, or triton"
        )

    _common_args = (
        x1,
        x1_weight,
        x2,
        x2_weight,
        res1,
        out1_fp4,
        out1_bs,
        out2,
        out_res1,
        out1,
        x1_epsilon,
        x2_epsilon,
        M,
        N1,
        N2,
        x1.stride(0),
        x2_stride_m,
        res1_stride_m,
        out1_fp4.stride(0),
        *out1_bs.stride(),
        out2_stride_m,
        out_res1_stride_m,
        out1_stride_m,
    )
    _common_kwargs = {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_N2": BLOCK_SIZE_N2,
        "MXFP4_QUANT_BLOCK_SIZE": MXFP4_QUANT_BLOCK_SIZE,
        "HAS_SECOND_INPUT": (x2 is not None),
        "FIRST_INPUT_RES": (res1 is not None),
        "FIRST_INPUT_OUT": output_unquantized_inp1,
        "SCALE_N": SCALE_N_valid,
        "SCALE_M_PAD": (SCALE_M if use_scale_shuffle_padding else 1),
        "SCALE_N_PAD": SCALE_N,
        "SHUFFLE": shuffle,
        "SHUFFLE_PAD": use_scale_shuffle_padding,
    }

    if use_gluon:
        # Aim for at least 32 CTAs to keep all WGPs fed.
        _TARGET_MIN_CTAS = 32
        ROWS_PER_CTA = max(1, min(8, M // _TARGET_MIN_CTAS))
        while ROWS_PER_CTA > 1 and M % ROWS_PER_CTA != 0:
            ROWS_PER_CTA //= 2
        grid = (triton.cdiv(M, ROWS_PER_CTA) * (1 if x2 is None else 2),)
        _gluon_fused_rms_mxfp4_quant_kernel[grid](
            *_common_args,
            **_common_kwargs,
            ROWS_PER_CTA=ROWS_PER_CTA,
        )
    else:
        grid = (M * (1 if x2 is None else 2),)
        _fused_rms_mxfp4_quant_kernel[grid](
            *_common_args,
            **_common_kwargs,
        )

    return (out1_fp4, out1_bs), out1, out2, out_res1


def fused_rms_gated_mxfp4_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor,
    eps: float,
    *,
    norm_before_gate: bool = True,
    activation: str = "silu",
    group_size: int | None = None,
    transpose_scale: bool = False,
    hadamard_rotate: bool = False,
):
    """
    Gated RMSNorm followed by MXFP4 quantization, the RMSNormGated + per-1x32
    activation quant sequence in front of an MXFP4 linear:
        norm_before_gate=True:  y = rms_norm(x) * weight * act(z)
        norm_before_gate=False: y = rms_norm(x * act(z)) * weight
    with the RMS taken over each group_size slice of the last dimension
    (the whole row if None). y is rounded to x.dtype, then quantized.

    Key parameters:
    - x, z: Matrices with shape (M, N), contiguous.
    - weight: Vector with shape (group_size,) or (N,) if group_size is None,
      shared by every group.
    - eps: Added to the mean of squares before the reciprocal square root.
    - norm_before_gate: Selects between the two formulas above. The default,
      True, is the order of RMSNormGated(norm_before_gate=True).
    - activation: "silu" (or "swish") or "sigmoid", applied to z.
    - group_size: Length of each RMS group along N, or None for the whole row.
      It must divide N and be a multiple of 32, so that no MXFP4 block spans
      two groups.
    - transpose_scale: If True, store out_bs column-major (strides (1, M)),
      the layout dynamic_mxfp4_quant returns. gemm_afp4wfp4 reads it
      faster than the row-major default once M reaches about 1024.
    - hadamard_rotate: If True, quantize
      y.view(M, N // 32, 32) @ (scipy.linalg.hadamard(32) / sqrt(32)),
      rotated in fp32 and rounded to x.dtype, with the per_1x32_f4_quant_hip
      scale ceil_pow2(amax / 6). The caller rotates the weight the same way.
      gfx950 only.

    Returns:
    - out_fp4: The output matrix with shape (M, N // 2).
    - out_bs: The e8m0 block scales with shape (M, N // 32), unshuffled.
    """
    _LOGGER.info("FUSED_RMS_GATED_MXFP4_QUANT: inp=%s", tuple(x.shape))

    MXFP4_QUANT_BLOCK_SIZE = 32
    if x.dim() != 2 or x.shape != z.shape:
        raise ValueError(
            f"x and z must be 2-D with the same shape, got {tuple(x.shape)} "
            f"and {tuple(z.shape)}"
        )
    if not (x.is_contiguous() and z.is_contiguous()):
        raise ValueError("x and z must be contiguous")
    if activation not in ("silu", "swish", "sigmoid"):
        raise ValueError(
            f"activation must be 'silu', 'swish' or 'sigmoid', got {activation!r}"
        )
    if hadamard_rotate and get_arch() != "gfx950":
        raise ValueError(
            f"hadamard_rotate requires gfx950 hardware FP4 conversion, got {get_arch()}"
        )
    M, N = x.shape
    G = N if group_size is None else int(group_size)
    if G <= 0 or N % G != 0 or G % MXFP4_QUANT_BLOCK_SIZE != 0:
        raise ValueError(
            f"group_size ({G}) must divide N ({N}) and be a multiple of "
            f"{MXFP4_QUANT_BLOCK_SIZE}"
        )
    if weight.numel() != G:
        raise ValueError(
            f"weight must have group_size ({G}) elements, got {weight.numel()}"
        )

    x = x.view(-1, G)
    z = z.view(-1, G)
    rows = x.shape[0]
    out_fp4 = torch.empty((rows, G // 2), dtype=torch.uint8, device=x.device)
    n_scales = N // MXFP4_QUANT_BLOCK_SIZE
    if transpose_scale:
        out_bs = torch.empty((n_scales, M), dtype=torch.uint8, device=x.device).T
    else:
        out_bs = torch.empty((M, n_scales), dtype=torch.uint8, device=x.device)

    BLOCK_SIZE_N = triton.next_power_of_2(G)
    # 512 elements (eight per lane) per warp: within 0.4 us of the fastest
    # split swept for group_size 128, M from 1 to 16384. It does not depend on
    # M, so neither does a row's result.
    BLOCK_SIZE_M = max(1, 512 // BLOCK_SIZE_N)
    num_warps = min(8, max(1, BLOCK_SIZE_N // 512))
    grid = (triton.cdiv(rows, BLOCK_SIZE_M),)
    _fused_rms_gated_mxfp4_quant_kernel[grid](
        x,
        z,
        weight.contiguous(),
        out_fp4,
        out_bs,
        eps,
        rows,
        G,
        N // G,
        x.stride(0),
        z.stride(0),
        out_fp4.stride(0),
        *out_bs.stride(),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=_get_activation_from_str(
            "silu" if activation == "swish" else activation
        ),
        HADAMARD_ROTATE=hadamard_rotate,
        num_warps=num_warps,
    )

    return out_fp4.view(M, N // 2), out_bs


def fused_flatten_mxfp4_quant(
    x: torch.Tensor,
):
    """
    Flatten the last two dimension of x and perform mxfp4 quantization along the last dimension

    Key parameters:
    - x: Matrix X with shape (M, N1, N2).

    Returns:
    - out: The output matrix with shape (M, (N1 * N2) // 2).
    - out_block_scales: The output matrix with shape (M, cdiv(N1 * N2, MXFP4_QUANT_BLOCK_SIZE)).
    """
    _LOGGER.info("FUSED_FLATTEN_MXFP4_QUANT: x=%s", tuple(x.shape))
    M, N1, N2 = x.shape

    MXFP4_QUANT_BLOCK_SIZE = 32
    BLOCK_SIZE_N2 = max(triton.next_power_of_2(N2), MXFP4_QUANT_BLOCK_SIZE)
    N = N1 * N2
    out = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    out_block_scales = torch.empty(
        (triton.cdiv(N, MXFP4_QUANT_BLOCK_SIZE), M),
        dtype=torch.uint8,
        device=x.device,
    ).T

    grid = (
        M,
        N1,
    )
    _fused_flatten_mxfp4_quant[grid](
        x,
        out,
        out_block_scales,
        *x.stride(),
        *out.stride(),
        *out_block_scales.stride(),
        N2,
        BLOCK_SIZE_N2,
        MXFP4_QUANT_BLOCK_SIZE,
    )

    return out, out_block_scales


def fused_reduce_act_mul_and_mxfp4_quant(
    x: torch.Tensor,
    activation: Literal["silu", "gelu", "gelu_tanh"],
    x2: torch.Tensor | None = None,
    scaling_mode: str = "even",
    shuffle: bool = False,
    scale_shuffle_padding: bool = False,
    dtype: torch.dtype | None = torch.bfloat16,
    round_to_input_dtype: bool = False,
    transpose_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply reduction along the first dimension and apply the activation function + per-token group quantization to MX FP4 format.
    If x2 is provided, the only reduction along the first dimension is applied to x2

    Args:
        if x is 3-dim,
            x: (SPK, M, 2*N1), dtype = fp32.
            x2: (SPK, M, 2*N1), dtype = fp32.

        if x is 2-dim,
            x: (M, 2*N1), dtype = fp16 or bf16.
            x2 must be None
            the kernel is essentially identical to aiter.ops.triton.fusions.activation.act_mul_and_mxfp4_group_quant

        activation: activation function to apply before quantization.
            - It splits the features into two parts and applies the activation to the first part.
            - Then, it adds the results together before quantization.
            - Supports the following activations:
                - "silu"
                - "gelu"
                - "gelu_tanh"

        scaling_mode: The method to calculate MX block scaling.
            - "even" (default): `even_round` in `quark.torch.quantization.utils`.
            - "ceil": 2^ceil(log2(amax / 6)), the scale per_1x32_f4_quant_hip
              uses by default (RoundUp), so a block never saturates.
        shuffle: Indicates whether to enable preshuffling of scales.
            - When enabled, scale dimensions (X, Y) are adjusted to be multiples of 8 and 256, respectively.
        dtype: dtype of y2. If None, y2 has the dtype of x2.
        round_to_input_dtype: Round act(x) * x_mul to the dtype of x before quantizing.
            - This makes the output bit-identical to running the act_mul in x's dtype
              and then dynamic_mxfp4_quant on its result. Default keeps fp32.
        transpose_scale: Return y_scale column-major (strides (1, M)), the layout
            dynamic_mxfp4_quant returns. Values are unchanged. Not supported
            together with shuffle / scale_shuffle_padding.
    Returns:
        tuple: (y, y_scale), y2
            if shuffle or scale_shuffle_padding:
                y: (M_pad, N1_pad), dtype = uint8
                y_scale: (M_pad, N1_pad), dtype = uint8
                y2: (M, N2), dtype = dtype

                where M_pad = cdiv(M, 256) * 256
                      N1_pad = cdiv(cdiv(N1, MXFP4_QUANT_BLOCK_SIZE), 8) * 8
            else:
                y: (M, N1), dtype = uint8
                y_scale: (M, cdiv(N1, MXFP4_QUANT_BLOCK_SIZE)), dtype = uint8
                y2: (M, N2), dtype = dtype

        A tuple of (y, y_scale).
    """
    _LOGGER.info(
        "FUSED_REDUCE_ACT_MUL_MXFP4_QUANT: x=%s activation=%s shuffle=%s",
        tuple(x.shape),
        activation,
        shuffle,
    )

    assert (
        x.dim() == 2 or x.dim() == 3
    ), "The number of dimentions for x should be 2 or 3"
    X_HAS_SPLITK = False
    x_num_splitk = 1
    N2 = 1
    y2 = None
    if x.dim() == 3:
        x_num_splitk, M, N1 = x.shape
        x_num_splitk, _, N2 = x2.shape
        assert (
            x.shape[0] == x2.shape[0] and x.shape[1] == x2.shape[1]
        ), "The first two dimensions should be identical between x and x2"
        assert (
            x_num_splitk > 1
        ), "x.shape[0] should be larger then 1 in x.dim() == 3 cases"
        X_HAS_SPLITK = True
        y2 = torch.empty(
            (M, N2), dtype=dtype if dtype is not None else x2.dtype, device=x2.device
        )
    else:
        M, N1 = x.shape
    # Activation (N/2) and storing results in uint8 (N/2) results in a feature dimension of N/4
    assert (
        N1 % 4 == 0
    ), "The last dimension for x1 should be multiple of 4 for acitvation, multiplication and mxfp4 quantization"
    assert scaling_mode in (
        "even",
        "ceil",
    ), f"scaling_mode must be 'even' or 'ceil', got {scaling_mode!r}"

    MXFP4_QUANT_BLOCK_SIZE = 32
    N_half = N1 // 2
    y = torch.empty((M, N_half // 2), dtype=torch.uint8, device=x.device)
    scaleN_valid = triton.cdiv(N_half, MXFP4_QUANT_BLOCK_SIZE)
    # Setting scale M to be multiple of 256 and scale N to be multiple of 8
    use_scale_shuffle_padding = shuffle or scale_shuffle_padding
    if use_scale_shuffle_padding:
        scaleM = triton.cdiv(M, 256) * 256
        scaleN = triton.cdiv(scaleN_valid, 8) * 8
    else:
        scaleM = M
        scaleN = scaleN_valid
    if transpose_scale:
        assert (
            not use_scale_shuffle_padding
        ), "transpose_scale is not supported with shuffle / scale_shuffle_padding"
        y_scale = torch.empty(
            (scaleN, scaleM),
            dtype=torch.uint8,
            device=x.device,
        ).T
    else:
        y_scale = torch.empty(
            (scaleM, scaleN),
            dtype=torch.uint8,
            device=x.device,
        )

    NUM_ITER = 1
    NUM_WARPS = 4
    NUM_STAGES = 1

    BLOCK_SIZE_M1 = 1 if M <= 128 else 4
    BLOCK_SIZE_M2 = 1 if M <= 128 else 4

    # for small N values
    if N_half <= 1024:
        BLOCK_SIZE_N1 = 32
    else:
        BLOCK_SIZE_N1 = 128

    if N2 <= 256:
        BLOCK_SIZE_N2 = 8
    elif N2 <= 1024:
        BLOCK_SIZE_N2 = 32
    else:
        BLOCK_SIZE_N2 = 128

    # shuffle requires block sizes to be multiple of 32
    if shuffle:
        BLOCK_SIZE_M1 = triton.cdiv(BLOCK_SIZE_M1, 32) * 32
        BLOCK_SIZE_N1 = triton.cdiv(BLOCK_SIZE_N1, 32) * 32

    # a 1x128 tile on 4 warps leaves most lanes idle and launches M * N_half / 128
    # programs. One warp over a wider row measured 1.02-3.8x faster on gfx950 for
    # N_half 2048..28672 and M 1..8192, the tile doesn't change the output bytes.
    if not shuffle and not X_HAS_SPLITK and N_half > 1024:
        BLOCK_SIZE_M1 = 1
        BLOCK_SIZE_N1 = 256 if M <= 64 else 512
        NUM_WARPS = 1

    num_pid = triton.cdiv(M, BLOCK_SIZE_M1) * triton.cdiv(
        N_half, BLOCK_SIZE_N1 * NUM_ITER
    )
    if X_HAS_SPLITK:
        num_pid += triton.cdiv(M, BLOCK_SIZE_M2) * triton.cdiv(N2, BLOCK_SIZE_N2)

    grid = (num_pid,)
    _fused_reduce_act_mul_and_dynamic_mxfp4_quant_kernel[grid](
        x,
        y,
        y_scale,
        x2,
        y2,
        0 if not X_HAS_SPLITK else x.stride(0),
        x.stride(0) if not X_HAS_SPLITK else x.stride(1),
        x.stride(1) if not X_HAS_SPLITK else x.stride(2),
        y.stride(0),
        y.stride(1),
        y_scale.stride(0),
        y_scale.stride(1),
        0 if not X_HAS_SPLITK else x2.stride(0),
        0 if not X_HAS_SPLITK else x2.stride(1),
        0 if not X_HAS_SPLITK else x2.stride(2),
        0 if not X_HAS_SPLITK else y2.stride(0),
        0 if not X_HAS_SPLITK else y2.stride(1),
        M=M,
        N1=N_half,
        N2=N2,
        BLOCK_SIZE_M1=BLOCK_SIZE_M1,
        BLOCK_SIZE_N1=BLOCK_SIZE_N1,
        BLOCK_SIZE_M2=BLOCK_SIZE_M2,
        BLOCK_SIZE_N2=BLOCK_SIZE_N2,
        NUM_ITER=NUM_ITER,
        NUM_STAGES=NUM_STAGES,
        MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
        SCALING_MODE=0 if scaling_mode == "even" else 1,
        ACTIVATION=_get_activation_from_str(activation) if activation else "",
        scaleN=scaleN_valid,
        scaleM_pad=(scaleM if use_scale_shuffle_padding else 1),
        scaleN_pad=scaleN,
        SHUFFLE=shuffle,
        X_HAS_SPLITK=X_HAS_SPLITK,
        X_NUM_KSPLIT=x_num_splitk,
        X_NUM_KSPLIT_POW2=triton.next_power_of_2(x_num_splitk),
        ROUND_ACT=round_to_input_dtype,
        num_warps=NUM_WARPS,
        waves_per_eu=0,
        num_stages=1,
    )

    return (y, y_scale), y2


def fused_reduce_rms_mxfp4_quant(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None = None,
    x2_weight: torch.Tensor | None = None,
    x2_epsilon: float = 0.0,
    x3: torch.Tensor | None = None,
    res1: torch.Tensor | None = None,
    shuffle: bool | None = False,
    scale_shuffle_padding: bool | None = False,
    output_unquantized_inp1=False,
    dtype=None,
    out3=None,
    args: str = "auto",
):
    """
    This op contains several steps:
        1. if res1 is not None, x1 = x1 + res1, and store x1 to out_res1
        2. perform RMS norm along the last dimenion for x1
        3. if x2 is not None, perform RMS norm along the last dimenion for x2
        4. perform mxfp4 quantization for x1 only
        5. if inp3 is not None, perform sum reduction along the first dimension, in the meantime, the x1 and x2 has to have the identical first diemsion as x3

    Key parameters:
    - x: Matrix X with shape (M, N1, N2).

    Returns:
    - out1_fp4: The output matrix with shape (M, N1 // 2).
    - out1_bs: The output matrix with shape (M, cdiv(N1, MXFP4_QUANT_BLOCK_SIZE)).
    - out2: The output matrix with shape (M, N2).
    - out_res1: The output matrix with shape (M, N1).
    - out3: The output matrix with shape (M, N3).
    - out1: The output matrix with shape (M, N1).

        always returns (out1_fp4, out1_bs), out1, out2, out_res1, out3
    """
    _LOGGER.info("FUSED_RMS_MXFP4_QUANT: inp1=%s", tuple(x1.shape))

    out_dtype = dtype if dtype is not None else x1.dtype
    MXFP4_QUANT_BLOCK_SIZE = 32
    SPK = 1
    HAS_SPLITK = False
    x1_stride_spk = 0
    x1_stride_m = 0
    if x1.dim() == 3:
        SPK, M, N1 = x1.shape
        assert SPK > 1, "Split-k dimension should have more than 1 element."
        HAS_SPLITK = True
        x1_stride_spk = x1.stride(0)
        x1_stride_m = x1.stride(1)
    else:
        M, N1 = x1.shape
        x1_stride_m = x1.stride(0)
    BLOCK_SIZE_N = max(triton.next_power_of_2(N1), MXFP4_QUANT_BLOCK_SIZE)

    BLOCK_SIZE_N2 = 1
    x2_stride_spk = 0
    x2_stride_m = 0
    if x2 is not None:
        if SPK > 1:
            _, _, N2 = x2.shape
            assert (
                x2.dim() == 3 and x1.shape[0] == SPK and x2.shape[1] == M
            ), f"Incompatible shapes {x1.shape=}, {x2.shape=}"
            x2_stride_spk = x2.stride(0)
            x2_stride_m = x2.stride(1)
        else:
            _, N2 = x2.shape
            x2_stride_m = x2.stride(0)
        BLOCK_SIZE_N2 = triton.next_power_of_2(N2)
    else:
        N2 = 0

    BLOCK_SIZE_N3 = 1
    x3_stride_spk = 0
    x3_stride_m = 0
    if x3 is not None:
        assert x3.dim() == 3 and x3.shape[0] == SPK and x3.shape[1] == M
        _, _, N3 = x3.shape
        BLOCK_SIZE_N3 = triton.next_power_of_2(N3)
        x3_stride_spk = x3.stride(0)
        x3_stride_m = x3.stride(1)
    else:
        N3 = 0

    assert N1 % 2 == 0
    BLOCK_SIZE_M = 1
    # BLOCK_SIZE_M = 32
    BLOCK_SIZE_N = max(BLOCK_SIZE_N, MXFP4_QUANT_BLOCK_SIZE)
    out1_fp4 = torch.empty((M, N1 // 2), dtype=torch.uint8, device=x1.device)
    SCALE_N_valid = triton.cdiv(N1, MXFP4_QUANT_BLOCK_SIZE)
    use_scale_shuffle_padding = shuffle or scale_shuffle_padding
    if use_scale_shuffle_padding:
        SCALE_M = triton.cdiv(M, 256) * 256
        SCALE_N = triton.cdiv(SCALE_N_valid, 8) * 8
        # BLOCK_SIZE_M = triton.cdiv(BLOCK_SIZE_M, 32) * 32
        BLOCK_SIZE_N = triton.cdiv(BLOCK_SIZE_N, 32) * 32
    else:
        SCALE_M = M
        SCALE_N = SCALE_N_valid
    out1_bs = torch.empty(
        (SCALE_M, SCALE_N),
        dtype=torch.uint8,
        device=x1.device,
    )

    out1 = None
    out1_stride_m = 0
    if output_unquantized_inp1:
        out1 = torch.empty((M, N1), dtype=out_dtype, device=x1.device)
        out1_stride_m = out1.stride(0)

    out_res1 = None
    res1_stride_m = 0
    out_res1_stride_m = 0
    if res1 is not None:
        out_res1 = torch.empty((M, N1), dtype=out_dtype, device=x1.device)
        res1_stride_m = res1.stride(0)
        out_res1_stride_m = out_res1.stride(0)

    out2 = None
    out2_stride_m = 0
    if x2 is not None:
        out2 = torch.empty((M, N2), dtype=out_dtype, device=x1.device)
        out2_stride_m = out2.stride(0)

    out3_stride_m = 0
    if x3 is not None:
        if out3 is None:
            out3 = torch.empty((M, N3), dtype=out_dtype, device=x1.device)
        out3_stride_m = out3.stride(0)

    r = 1
    if HAS_SPLITK:
        r = 3
    elif x2 is not None:
        r = 2
    grid = (triton.cdiv(M, BLOCK_SIZE_M) * r,)

    # check if args is gluon and arch is not gfx1250
    if args == "gluon" and get_arch() not in ("gfx1250", "gfx1250-strict"):
        _LOGGER.warning(
            "Gluon kernel is not supported on this arch, defaulting to triton kernel"
        )

    # select kernel based on args and arch
    kernel = (
        _gluon_fused_reduce_rms_mxfp4_quant_kernel
        if (args in ["gluon", "auto"]) and get_arch() in ("gfx1250", "gfx1250-strict")
        else _fused_reduce_rms_mxfp4_quant_kernel
    )

    kernel[grid](
        x1,
        x1_weight,
        x2,
        x2_weight,
        x3,
        res1,
        out1_fp4,
        out1_bs,
        out1,
        out2,
        out3,
        out_res1,
        x1_epsilon,
        x2_epsilon,
        M,
        N1,
        N2,
        N3,
        x1_stride_spk,
        x1_stride_m,
        x2_stride_spk,
        x2_stride_m,
        x3_stride_spk,
        x3_stride_m,
        res1_stride_m,
        out1_fp4.stride(0),
        *out1_bs.stride(),
        out1_stride_m,
        out2_stride_m,
        out3_stride_m,
        out_res1_stride_m,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_N2=BLOCK_SIZE_N2,
        BLOCK_SIZE_N3=BLOCK_SIZE_N3,
        MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
        HAS_SECOND_INPUT=(x2 is not None),
        FIRST_INPUT_RES=(res1 is not None),
        FIRST_INPUT_OUT=output_unquantized_inp1,
        HAS_SPLITK=HAS_SPLITK,
        NUM_SPLITK=SPK,
        NUM_SPLITK_POW2=triton.next_power_of_2(SPK),
        SCALE_N=SCALE_N_valid,
        SCALE_M_PAD=(SCALE_M if use_scale_shuffle_padding else 1),
        SCALE_N_PAD=SCALE_N,
        SHUFFLE=shuffle,
        SHUFFLE_PAD=use_scale_shuffle_padding,
    )

    return (out1_fp4, out1_bs), out1, out2, out_res1, out3


def fused_dynamic_mxfp4_quant_moe_sort(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    topk: int,
    block_size: int = 32,
    scaling_mode: str = "even",
    args: str = "auto",
):
    """
    Fusing dynamic_mxfp4_quant and moe_mxfp4_sort

    Args:
        x: The input tensor, typically fp16 or bf16.
        scaling_mode: The method to calculate MX block scaling. Only "even"
            (`even_round` in `quark.torch.quantization.utils`) is supported;
            `aiter.ops.triton.quant.dynamic_mxfp4_quant` also has "ceil" and
            "roundup".
        sorted_ids: The indices used for sorting.

    shuffle is not supported here

    Returns:
        A tuple of (x_fp4, blockscale_e8m0).

    Raises:
        ValueError: If ``scaling_mode`` is not "even".
    """
    if scaling_mode != "even":
        raise ValueError(
            "fused_dynamic_mxfp4_quant_moe_sort supports scaling_mode='even' only, "
            f"got {scaling_mode!r}"
        )
    # Assume x is 2D-Tensor for now
    M, N = x.shape

    assert (N // 2) % 2 == 0

    # This is fixed by spec for MXFP4. Do not tune this.
    # For performance, perhaps, we should look at passing multiple of 32 column blocks
    # that a triton program can process
    MXFP4_QUANT_BLOCK_SIZE = 32

    x_fp4 = torch.empty((M, N // 2), dtype=torch.uint8, device=x.device)
    # scaleM = triton.cdiv(M, 32) * 32
    scaleN_valid = triton.cdiv(N, MXFP4_QUANT_BLOCK_SIZE)
    # scaleN = triton.cdiv(scaleN_valid, 8) * 8
    scaleN = scaleN_valid

    # Smaller quant block for small token counts reduces wasted masked work
    # and register pressure. 128 is optimal for large M (better amortization).
    if M <= 32:
        BLOCK_SIZE_Mx = 32
    else:
        BLOCK_SIZE_Mx = 128

    BLOCK_SIZE_M, BLOCK_SIZE_N = 32, 8
    BLOCK_SIZE_M_u32, BLOCK_SIZE_N_u32 = 16, 4

    N_i = scaleN
    M_o, N_o = sorted_ids.shape[0], N_i
    assert (N_i // 2) % 2 == 0
    assert block_size % BLOCK_SIZE_M == 0

    blockscale_e8m0_sorted = torch.empty(
        (
            triton.cdiv(M_o, BLOCK_SIZE_M),
            triton.cdiv(N_o, BLOCK_SIZE_N),
            BLOCK_SIZE_N_u32,
            BLOCK_SIZE_M_u32,
            4,
        ),
        dtype=torch.uint8,
        device=x.device,
    )  # .fill_(0)

    num_pid = triton.cdiv(M, BLOCK_SIZE_Mx) * scaleN + triton.cdiv(
        M_o, BLOCK_SIZE_M
    ) * triton.cdiv(N_i, BLOCK_SIZE_N)

    if args == "gluon" and get_arch() not in ("gfx1250", "gfx1250-strict"):
        raise ValueError("Gluon is only supported on gfx1250")

    kernel = (
        _gluon_fused_dynamic_mxfp4_quant_moe_sort_kernel
        if (args in ["gluon", "auto"] and get_arch() in ("gfx1250", "gfx1250-strict"))
        else _fused_dynamic_mxfp4_quant_moe_sort_kernel
    )

    kernel[(num_pid,)](
        x,
        x_fp4,
        sorted_ids,
        num_valid_ids,
        blockscale_e8m0_sorted,
        M,
        N,
        scaleN,
        *x.stride(),
        *x_fp4.stride(),
        *blockscale_e8m0_sorted.stride(),
        token_num=token_num,
        N_i=N_i,
        MXFP4_QUANT_BLOCK_SIZE=MXFP4_QUANT_BLOCK_SIZE,
        BLOCK_SIZE_Mx=BLOCK_SIZE_Mx,
        BLOCK_SIZE_M=BLOCK_SIZE_M // 2,
        BLOCK_SIZE_N=BLOCK_SIZE_N // 2,
        TOPK=topk,
    )

    # The blockscale buffer is allocated with padded N (rounded up to
    # BLOCK_SIZE_N).  Returning the padded view keeps the layout identical to
    # ``e8m0_shuffle`` so downstream MoE GEMM kernels can use the same padded
    # scale stride for any ``inter_dim/32``.  Padded columns are zero, so they
    # contribute no extra signal.
    padded_N_o = triton.cdiv(N_o, BLOCK_SIZE_N) * BLOCK_SIZE_N
    return (
        x_fp4.view(dtypes.fp4x2),
        blockscale_e8m0_sorted.view(dtypes.fp8_e8m0).view(-1, padded_N_o),
    )


_fused_quant_fp8_sort_repr = make_kernel_repr(
    "_fused_quant_fp8_sort_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "QUANT_BLOCK_SIZE",
        "TOPK",
    ],
)


@triton.jit(repr=_fused_quant_fp8_sort_repr)
def _fused_quant_fp8_sort_kernel(
    # Pointers
    input_ptr,
    sorted_ids_ptr,
    num_valid_ids_ptr,
    x_fp8_ptr,
    scale_sorted_ptr,
    # Input/Output strides
    stride_input_m: tl.constexpr,
    stride_input_n: tl.constexpr,
    stride_x_fp8_m: tl.constexpr,
    stride_x_fp8_n: tl.constexpr,
    stride_scale_o3: tl.constexpr,
    stride_scale_o2: tl.constexpr,
    stride_scale_o1: tl.constexpr,
    stride_scale_o0: tl.constexpr,
    # Problem size
    M_input: tl.constexpr,
    N_input: tl.constexpr,
    N_scale_cols: tl.constexpr,
    token_num: tl.constexpr,
    # Block configuration
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,  # quant_block_size / 2
    QUANT_BLOCK_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    # Quantization parameters
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
):
    pid_m = tl.program_id(0) * 2
    pid_n = tl.program_id(1) * 2

    num_valid_ids = tl.load(num_valid_ids_ptr)
    if pid_m * BLOCK_SIZE_M >= num_valid_ids:
        return

    out = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.uint32)

    for i in range(4):
        m = i % 2 * BLOCK_SIZE_M  # 0 or BLOCK_SIZE_M
        n = i // 2 * BLOCK_SIZE_N  # 0 or BLOCK_SIZE_N

        sorted_ids_offs_m = pid_m * BLOCK_SIZE_M + m + tl.arange(0, BLOCK_SIZE_M)
        sorted_ids_mask = sorted_ids_offs_m < num_valid_ids
        sorted_ids = tl.load(
            sorted_ids_ptr + sorted_ids_offs_m,
            mask=sorted_ids_mask,
            other=0,
        )
        topk_ids = sorted_ids >> 24
        token_ids = sorted_ids & 0xFFFFFF

        if TOPK == 1:
            original_m_idx = token_ids
        else:
            original_m_idx = token_ids * TOPK + topk_ids

        input_offs_n = (pid_n * BLOCK_SIZE_N + n) * QUANT_BLOCK_SIZE + tl.arange(
            0, BLOCK_SIZE_N * QUANT_BLOCK_SIZE
        )
        input_offs = (
            original_m_idx[:, None] * stride_input_m
            + input_offs_n[None, :] * stride_input_n
        )
        input_mask = (original_m_idx < M_input)[:, None] & (input_offs_n < N_input)[
            None, :
        ]

        x = tl.load(input_ptr + input_offs, mask=input_mask, other=0.0).to(tl.float32)

        x_reshaped = x.reshape(BLOCK_SIZE_M * BLOCK_SIZE_N, QUANT_BLOCK_SIZE)

        amax = tl.max(tl.abs(x_reshaped), axis=-1, keep_dims=True)

        amax = amax.to(tl.int32, bitcast=True)
        amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
        amax = amax.to(tl.float32, bitcast=True)

        scale_e8m0_unbiased = tl.log2(amax).floor() - tl.log2(DTYPE_MAX).floor()
        scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)

        quant_scale = tl.exp2(-scale_e8m0_unbiased)
        x_fp8 = tl.clamp(x_reshaped * quant_scale, DTYPE_MIN, DTYPE_MAX)
        x_fp8 = x_fp8.reshape(BLOCK_SIZE_M, BLOCK_SIZE_N * QUANT_BLOCK_SIZE)

        scale_e8m0 = (scale_e8m0_unbiased.to(tl.uint8) + 127).to(tl.uint8)
        scale_e8m0 = scale_e8m0.reshape(BLOCK_SIZE_M, BLOCK_SIZE_N)  # [BLOCK_SIZE_M]

        out_offs_n = (pid_n * BLOCK_SIZE_N + n) * QUANT_BLOCK_SIZE + tl.arange(
            0, BLOCK_SIZE_N * QUANT_BLOCK_SIZE
        )
        out_offs = (
            original_m_idx[:, None] * stride_x_fp8_m
            + out_offs_n[None, :] * stride_x_fp8_n
        )
        out_mask = (original_m_idx < M_input)[:, None] & (out_offs_n < N_input)[None, :]
        tl.store(
            x_fp8_ptr + out_offs, x_fp8.to(x_fp8_ptr.type.element_ty), mask=out_mask
        )

        out = out | (scale_e8m0.to(tl.uint32) << (i * 8))

    offs_0 = tl.arange(0, BLOCK_SIZE_M)
    offs_1 = tl.arange(0, BLOCK_SIZE_N)
    offs_2 = pid_n // 2
    offs_3 = pid_m // 2
    offs = (
        offs_0[:, None] * stride_scale_o0
        + offs_1[None, :] * stride_scale_o1
        + offs_2 * stride_scale_o2
        + offs_3 * stride_scale_o3
    )
    tl.store(scale_sorted_ptr + offs, out)


def fused_quant_fp8_sort(
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
    block_size: int = 32,
    quant_block_size: int = 8,
    quant_dtype: torch.dtype = dtypes.fp8,
) -> tuple[torch.Tensor, torch.Tensor]:
    BLOCK_SIZE_M = block_size
    BLOCK_SIZE_N = quant_block_size
    BLOCK_SIZE_M_u32 = BLOCK_SIZE_M // 2
    BLOCK_SIZE_N_u32 = BLOCK_SIZE_N // 2

    M, N = input.shape
    assert (
        N % quant_block_size == 0
    ), f"N ({N}) must be multiple of quant_block_size ({quant_block_size})"
    assert block_size % 32 == 0, "block_size must be multiple of 32"

    N_blocks = triton.cdiv(N, block_size)

    if quant_dtype == dtypes.fp8 or quant_dtype == torch.float8_e4m3fn:
        DTYPE_MAX = 448.0
        DTYPE_MIN = -448.0
    else:
        DTYPE_MAX = 448.0
        DTYPE_MIN = -448.0

    x_fp8 = torch.empty_like(input, dtype=quant_dtype, device=input.device)
    M_o, N_o = sorted_ids.shape[0], N_blocks

    # [M_sorted_blocks/2, N_blocks/2, BLOCK_SIZE_N_u32, BLOCK_SIZE_M_u32]
    scale_e8m0_packed = torch.empty(
        (
            triton.cdiv(M_o, BLOCK_SIZE_M),
            triton.cdiv(N_o, BLOCK_SIZE_N),
            BLOCK_SIZE_N_u32,
            BLOCK_SIZE_M_u32,
        ),
        dtype=torch.uint32,
        device=input.device,
    )

    grid = (
        triton.cdiv(M_o, BLOCK_SIZE_M),  # 32
        triton.cdiv(N_o, BLOCK_SIZE_N),  # 8
    )

    _fused_quant_fp8_sort_kernel[grid](
        input,
        sorted_ids,
        num_valid_ids,
        x_fp8,
        scale_e8m0_packed,
        *input.stride(),
        *x_fp8.stride(),
        *scale_e8m0_packed.stride(),
        M_input=M,
        N_input=N,
        N_scale_cols=N_blocks,
        token_num=token_num,
        BLOCK_SIZE_M=BLOCK_SIZE_M // 2,
        BLOCK_SIZE_N=BLOCK_SIZE_N // 2,
        QUANT_BLOCK_SIZE=32,
        TOPK=M // token_num,
        DTYPE_MAX=DTYPE_MAX,
        DTYPE_MIN=DTYPE_MIN,
    )

    return x_fp8, scale_e8m0_packed.view(dtypes.fp8_e8m0).view(-1, N_o)
