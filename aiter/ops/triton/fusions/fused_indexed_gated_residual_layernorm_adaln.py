# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.fusions.fused_indexed_gated_residual_layernorm_adaln import (
    _fused_indexed_gated_residual_layernorm_adaln_kernel,
    _get_config,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()


def fused_indexed_gated_residual_layernorm_adaln(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    h_out: torch.Tensor | None = None,
    round_intermediate: bool = False,
    rms_norm: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated residual add, normalization and table-indexed adaLN in one kernel.

        h[m]   = residual[m] + gate[indices[m]] * x[m]
        out[m] = norm(h[m]) * (1 + scale[indices[m]]) + shift[indices[m]]

    Use LayerNorm by default or RMSNorm for MiniMax-H3.
    This is the step between two branches of a diffusion transformer block: it
    closes one branch into the residual stream (``fused_indexed_gated_residual``)
    and opens the next one (``fused_layernorm_indexed_adaln``), for example
    SGLang's ``ScaleResidualLayerNormScaleShift``. Run as two kernels, h is
    written and read back; here it is written once and normalised from
    registers or cache.

    For a per-sample modulation of shape [B, N], pass the table as is and set
    ``indices[m]`` to the sample of token m; for a per-frame one [B, F, 1, N],
    flatten it to [B * F, N] and index the frame of token m.

    For LayerScale, pass a vector gate [N] and omit indices, shift and scale.
    The kernel uses that gate for all rows and returns norm(h) without adaLN.

    Key parameters:
    - residual: [M, N] residual stream, bf16, fp16 or fp32
    - x: [M, N] branch output, same dtype as residual or fp16/bf16 for fp32 residual
    - gate: [G, N] table, None for a gate of 1, or a contiguous [N] LayerScale
      vector. The gate has the same dtype as residual.
    - shift, scale: [G, N] tables in the residual dtype. Omit both for LayerScale.
    - indices: [M] int32/int64, one table row per token. Omit for LayerScale.
    - eps: normalization epsilon
    - weight: optional [N] gain for either norm
    - bias: optional [N] offset for LayerNorm only
    - rms_norm: use RMSNorm without mean subtraction instead of LayerNorm
    - out: optional [M, N] destination with the requested output dtype
    - out_dtype: defaults to the residual dtype. With an fp32 residual, use
      fp16 or bf16 to narrow only the normalized output at the final store.
    - h_out: optional [M, N] destination of the new residual stream; may be
      ``residual`` (in-place update)
    - round_intermediate: round the gated product to the residual dtype before
      the add and disable fused multiply-add.

    h is rounded to the residual dtype, as the unfused residual stream is, and the
    normalization statistics are of the rounded values, in fp32.

    All operands are on one GPU and need unit stride along N; rows may be
    strided. The output buffers must have disjoint memory ranges.

    Returns:
    - (out, h): both [M, N]. Only out uses out_dtype. h keeps the residual dtype.
    """
    _LOGGER.info(
        "FUSED_INDEXED_GATED_RESIDUAL_LAYERNORM_ADALN: residual=%s table=%s idx=%s",
        tuple(residual.shape),
        tuple(scale.shape) if scale is not None else None,
        tuple(indices.shape) if indices is not None else None,
    )
    assert not rms_norm or bias is None, "RMSNorm does not use bias"
    assert residual.ndim == 2, f"residual must be 2-D, got {tuple(residual.shape)}"
    assert residual.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ), f"unsupported dtype: {residual.dtype}"
    M, N = residual.shape
    assert x.shape == residual.shape, f"x must be [{M}, {N}], got {tuple(x.shape)}"
    broadcast_gate = indices is None
    if broadcast_gate:
        assert shift is None and scale is None, "LayerScale has no modulation tables"
        assert gate is not None and gate.shape == (N,), "expected gate [N]"
        assert gate.device == residual.device and gate.dtype == residual.dtype
        assert gate.is_contiguous()
        tables = []
    else:
        assert shift is not None and scale is not None
        tables = [("shift", shift), ("scale", scale)]
        if gate is not None:
            tables.append(("gate", gate))
        for name, t in tables:
            assert (
                t.ndim == 2 and t.shape[1] == N
            ), f"{name} table must be [G, {N}], got {tuple(t.shape)}"
        assert shift.shape == scale.shape, "shift and scale must have the same shape"
        assert (
            gate is None or gate.shape == shift.shape
        ), "gate and shift must have the same shape"
        assert indices.shape == (
            M,
        ), f"indices must be [{M}], got {tuple(indices.shape)}"
        assert indices.dtype in (
            torch.int32,
            torch.int64,
        ), "indices must be int32/int64"
        assert indices.is_contiguous(), "indices must be contiguous"
    for name, p in (("weight", weight), ("bias", bias)):
        assert p is None or p.shape == (
            N,
        ), f"{name} must be [{N}], got {tuple(p.shape)}"
        assert (
            p is None or p.device == residual.device
        ), f"{name} must be on {residual.device}"
        # The kernel indexes these with the column offset alone.
        assert p is None or p.is_contiguous(), f"{name} must be contiguous"
    check_outputs = out is not None and h_out is not None
    if out_dtype is None:
        out_dtype = residual.dtype
    assert out_dtype == residual.dtype or (
        residual.dtype == torch.float32 and out_dtype in (torch.float16, torch.bfloat16)
    ), f"unsupported output dtype {out_dtype} for {residual.dtype} residual"
    if out is None:
        out = torch.empty_like(residual, dtype=out_dtype)
    else:
        assert out.dtype == out_dtype, f"out must be {out_dtype}"
    if h_out is None:
        h_out = torch.empty_like(residual)
    if residual.dtype == torch.float32:
        assert x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    else:
        assert x.dtype == residual.dtype, f"x must be {residual.dtype}"
    outputs = [("out", out), ("h_out", h_out)]
    for name, t in [("h_out", h_out)] + tables:
        assert t.dtype == residual.dtype, f"{name} must be {residual.dtype}"
    operands = [("x", x)] + outputs + tables
    for name, t in outputs:
        assert t.shape == residual.shape, f"{name} must be [{M}, {N}]"
    assert residual.is_cuda, "residual must be a CUDA tensor"
    if indices is not None:
        assert indices.device == residual.device
    for name, t in operands:
        assert t.device == residual.device, f"{name} must be on {residual.device}"
    for name, t in [("residual", residual)] + operands:
        assert N <= 1 or t.stride(1) == 1, f"{name} must have unit stride along N"
    if M == 0 or N == 0:
        return out, h_out

    if check_outputs:
        # Include the padding between rows in each destination's address range.
        out_start = out.data_ptr()
        h_start = h_out.data_ptr()
        out_end = out_start + ((M - 1) * out.stride(0) + N) * out.element_size()
        h_end = h_start + ((M - 1) * h_out.stride(0) + N) * h_out.element_size()
        assert (
            out_end <= h_start or h_end <= out_start
        ), "out and h_out must not overlap"

    config = _get_config(
        M, N, residual.element_size() * 8, broadcast_gate, rms_norm, round_intermediate
    )
    # A row narrower than the tile shrinks it rather than mask most lanes off.
    BLOCK_N = min(config.pop("BLOCK_N"), triton.next_power_of_2(N))
    BLOCK_M = min(config.pop("BLOCK_M"), triton.next_power_of_2(M))

    _fused_indexed_gated_residual_layernorm_adaln_kernel[(triton.cdiv(M, BLOCK_M),)](
        out,
        h_out,
        residual,
        x,
        gate,
        shift,
        scale,
        weight,
        bias,
        indices,
        M,
        N,
        residual.stride(0),
        x.stride(0),
        h_out.stride(0),
        out.stride(0),
        0 if gate is None else gate.stride(0),
        0 if shift is None else shift.stride(0),
        0 if scale is None else scale.stride(0),
        eps,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        SINGLE_TILE=BLOCK_N >= N,
        HAS_GATE=gate is not None,
        ROUND_INTERMEDIATE=round_intermediate and gate is not None,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        RMS_NORM=rms_norm,
        BROADCAST_GATE=broadcast_gate,
        **config,
        # With fusion the compiler may contract the rounded product back into an
        # fma, which silently drops round_intermediate.
        enable_fp_fusion=not round_intermediate,
    )
    return out, h_out
