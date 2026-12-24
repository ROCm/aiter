# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


from torch import Tensor

from aiter.ops.enum import QuantType

from ..jit.core import compile_ops
from ..utility import dtypes
from .fused_qk_norm_rope_cache_quant import _fused_qk_rmsnorm


@compile_ops(
    "module_fused_qk_rmsnorm_group_quant",
    fc_name="fused_qk_rmsnorm_group_quant",
    develop=True,
)
def _fused_qk_rmsnorm_group_quant_kernel(
    q_out_quantized: Tensor | None = None,
    q_out_scale: Tensor | None = None,
    q: Tensor | None = None,
    q_weight: Tensor | None = None,
    q_epsilon: float = 1e-6,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    group_size: int = 128,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
    floor_1e30: bool = False,
) -> None: ...


@compile_ops(
    "module_fused_qk_rmsnorm_group_quant",
    fc_name="fused_qk_rmsnorm_per_token_quant",
    develop=True,
)
def _fused_qk_rmsnorm_per_token_quant_kernel(
    q_out_quantized: Tensor,
    q_out_scale: Tensor,
    q: Tensor,
    q_weight: Tensor,
    q_epsilon: float,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    gemma_norm: bool = False,
) -> None: ...


def fused_qk_rmsnorm_group_quant(
    q_out_quantized: Tensor | None = None,
    q_out_scale: Tensor | None = None,
    q: Tensor | None = None,
    q_weight: Tensor | None = None,
    q_epsilon: float = 1e-6,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    group_size: int = 128,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
    floor_1e30: bool = False,
) -> None:
    """Fused QK RMSNorm with per-group quantization on ``q``.

    When ``floor_1e30=True`` (gfx950, BF16, FP8, E8M0 ``group_size=32``,
    no residual, ``gemma_norm=False``), floors group amax at ``1e-30`` and
    clamps scaled values to ``[-448, 448]`` without ``v_rcp_f32``. The
    ``fused_qk_rmsnorm`` wrapper intentionally omits ``floor_1e30``.
    """
    # No-quant mode: when q_out_scale is None we only do RMSNorm and write to q_out_unquantized.
    no_quant = q_out_scale is None
    if no_quant:
        if q_out_unquantized is None:
            raise ValueError(
                "fused_qk_rmsnorm_group_quant: q_out_unquantized must be provided "
                "when q_out_scale is None (no-quant mode)"
            )
    else:
        if group_size <= 0:
            raise ValueError(
                "fused_qk_rmsnorm_group_quant requires group_size > 0; "
                "use fused_qk_rmsnorm_per_token_quant for per-token quant"
            )
        if q_out_quantized is None:
            raise ValueError(
                "fused_qk_rmsnorm_group_quant: q_out_quantized must be provided "
                "when q_out_scale is provided (quant mode)"
            )
        if q_out_quantized.dtype not in (dtypes.fp8, dtypes.fp4x2):
            raise ValueError(
                "fused_qk_rmsnorm_group_quant currently supports fp8/fp4x2 output quant only; "
                f"got {q_out_quantized.dtype}"
            )
        if q_out_quantized.dtype == dtypes.fp4x2:
            if transpose_scale:
                raise ValueError(
                    "fused_qk_rmsnorm_group_quant fp4x2 currently does not support transpose_scale=True"
                )
            n1 = q.size(1)
            if n1 % 2 != 0:
                raise ValueError(
                    f"q.size(1) must be even for fp4x2 packed output, got {n1}"
                )
            expected_packed = n1 // 2
            if q_out_quantized.size(1) != expected_packed:
                raise ValueError(
                    f"fp4x2 q_out_quantized.size(1) should be {expected_packed} "
                    f"(n1//2 packed), got {q_out_quantized.size(1)}"
                )

    if q_out_scale is not None and q_out_scale.dtype == dtypes.fp8_e8m0:
        # The kernel reads a uint8 scale as the same E8M0 one. Passing the bytes
        # keeps the op compilable: inductor does not decompose a mutating op
        # whose mutated input is float8_e8m0fnu (it skips the node as an
        # unsupported dtype, then fails with "auto_functionalized_v2 was not
        # removed"). The view is free and writes the caller's tensor.
        q_out_scale = q_out_scale.view(dtypes.u8)
    _fused_qk_rmsnorm_group_quant_kernel(
        q_out_quantized,
        q_out_scale,
        q,
        q_weight,
        q_epsilon,
        q_out_unquantized,
        k_out,
        q_res_out,
        k,
        k_weight,
        k_epsilon,
        q_residual,
        group_size,
        transpose_scale,
        gemma_norm,
        floor_1e30,
    )


def fused_qk_rmsnorm_per_token_quant(
    q_out_quantized: Tensor,
    q_out_scale: Tensor,
    q: Tensor,
    q_weight: Tensor,
    q_epsilon: float,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    gemma_norm: bool = False,
) -> None:
    if q_out_quantized.dtype != dtypes.fp8:
        raise ValueError(
            "fused_qk_rmsnorm_per_token_quant currently supports fp8 output quant only; "
            f"got {q_out_quantized.dtype}"
        )
    if q_out_scale.dim() != 2 or q_out_scale.size(1) != 1:
        raise ValueError(
            "fused_qk_rmsnorm_per_token_quant expects q_out_scale with shape [m, 1]"
        )

    _fused_qk_rmsnorm_per_token_quant_kernel(
        q_out_quantized,
        q_out_scale,
        q,
        q_weight,
        q_epsilon,
        q_out_unquantized,
        k_out,
        q_res_out,
        k,
        k_weight,
        k_epsilon,
        q_residual,
        gemma_norm,
    )


def fused_qk_rmsnorm(
    q_out_quantized: Tensor | None = None,
    q_out_scale: Tensor | None = None,
    q: Tensor | None = None,
    q_weight: Tensor | None = None,
    q_epsilon: float = 1e-6,
    q_out_unquantized: Tensor | None = None,
    k_out: Tensor | None = None,
    q_res_out: Tensor | None = None,
    k: Tensor | None = None,
    k_weight: Tensor | None = None,
    k_epsilon: float | None = None,
    q_residual: Tensor | None = None,
    gemma_norm: bool = False,
    quant_type: QuantType | None = QuantType.No,
    group_size: int | None = None,
    transpose_scale: bool = False,
) -> None:
    # Centralized interface
    if quant_type == QuantType.No:
        _fused_qk_rmsnorm(
            q_out_quantized, q, q_weight, q_epsilon, k_out, k, k_weight, k_epsilon
        )
        return
    elif quant_type == QuantType.per_Tensor:
        raise NotImplementedError("fused_qk_rmsnorm + per_tensor quant not supported")
    elif quant_type == QuantType.per_Token:
        fused_qk_rmsnorm_per_token_quant(
            q_out_quantized,
            q_out_scale,
            q,
            q_weight,
            q_epsilon,
            q_out_unquantized,
            k_out,
            q_res_out,
            k,
            k_weight,
            k_epsilon,
            q_residual,
            gemma_norm,
        )
        return
    elif group_size is None:
        if quant_type in [
            QuantType.per_1x128,
            QuantType.per_128x128,
            QuantType.per_256x128,
            QuantType.per_1024x128,
        ]:
            group_size = 128
        elif quant_type in [QuantType.per_1x32]:
            group_size = 32
    fused_qk_rmsnorm_group_quant(
        q_out_quantized,
        q_out_scale,
        q,
        q_weight,
        q_epsilon,
        q_out_unquantized,
        k_out,
        q_res_out,
        k,
        k_weight,
        k_epsilon,
        q_residual,
        group_size,
        transpose_scale,
        gemma_norm,
    )
