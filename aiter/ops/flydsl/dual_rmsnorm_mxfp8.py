# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL ``fused_dual_rmsnorm_mxfp8_quant`` for gfx1250.

Same contract as the Triton op in
``aiter/ops/triton/quant/fused_mxfp8_quant.py``, and the same bytes: Q ``(M,
KQ)`` goes through RMSNorm to MXFP8 (E4M3 ``(M, KQ)`` + E8M0 ``(M, KQ //
32)``), KV ``(M, KK)`` through RMSNorm to BF16. That op dispatches here on
gfx1250 with ``AITER_FLYDSL_DUAL_RMSNORM_MXFP8=1`` when
:func:`dual_rmsnorm_mxfp8_supported` accepts the call.
"""

import flydsl.expr as fx
import torch

from .kernels.dual_rmsnorm_mxfp8_gfx1250 import (
    build_dual_rmsnorm_mxfp8_gfx1250,
    dims_supported,
)
from .kernels.tensor_shim import _run_compiled

# (rows up to, waves a row, rows a block); the first match wins. A few rows
# run on several waves each (latency), many on one wave each (no LDS, no
# barrier). Measured on MI455X with KQ = 1280, KK = 512.
_CONFIGS = (
    (2048, 4, 1),
    (8192, 2, 1),
    (None, 1, 4),
)


def _config(rows: int) -> tuple[int, int]:
    for limit, waves_per_row, rows_per_block in _CONFIGS:
        if limit is None or rows <= limit:
            return waves_per_row, rows_per_block
    raise AssertionError("_CONFIGS must end with an unbounded entry")


def _rows_ok(t: torch.Tensor, dtype: torch.dtype, align: int) -> bool:
    """2D, ``dtype``, unit-stride rows whose starts are ``align``-byte aligned."""
    return (
        t.dim() == 2
        and t.dtype == dtype
        and t.stride(1) == 1
        and t.data_ptr() % align == 0
        and (t.shape[0] <= 1 or (t.stride(0) * t.element_size()) % align == 0)
    )


def dual_rmsnorm_mxfp8_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    yq: torch.Tensor,
    sq: torch.Tensor,
    yk: torch.Tensor,
) -> bool:
    """Whether the FlyDSL kernel takes this call (shapes already checked):
    BF16 Q / KV / weights, E4M3FN + uint8 + BF16 outputs, all on the current
    device, rows with unit stride aligned for the kernel's 16 B (inputs, KV
    out) and 8 B (Q out) accesses, and widths :func:`dims_supported` accepts
    (DeepSeek-V4.1: KQ = 1280, KK = 512)."""
    bf16 = torch.bfloat16
    weights_ok = all(
        w.dtype == bf16 and w.is_contiguous() and w.data_ptr() % 16 == 0
        for w in (q_weight, k_weight)
    )
    return (
        dims_supported(q.shape[1], k.shape[1])
        and weights_ok
        and _rows_ok(q, bf16, 16)
        and _rows_ok(k, bf16, 16)
        and _rows_ok(yk, bf16, 16)
        and _rows_ok(yq, torch.float8_e4m3fn, 8)
        and _rows_ok(sq, torch.uint8, 1)
        and len({t.device for t in (q, k, q_weight, k_weight, yq, sq, yk)}) == 1
        # The compiled handle launches on the device current when it loaded.
        and q.device.index == torch.cuda.current_device()
    )


def flydsl_fused_dual_rmsnorm_mxfp8_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps_q: float,
    eps_k: float,
    yq: torch.Tensor,
    sq: torch.Tensor,
    yk: torch.Tensor,
    amax_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write RMSNorm(q) as MXFP8 into ``yq`` / ``sq`` and RMSNorm(k) into ``yk``.

    The caller checks :func:`dual_rmsnorm_mxfp8_supported` first.
    """
    rows = q.shape[0]
    if rows == 0:
        return yq, sq, yk
    waves_per_row, rows_per_block = _config(rows)
    _run_compiled(
        build_dual_rmsnorm_mxfp8_gfx1250(
            q.shape[1], k.shape[1], waves_per_row, rows_per_block
        ),
        q.data_ptr(),
        k.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        yq.data_ptr(),
        sq.data_ptr(),
        yk.data_ptr(),
        rows,
        (rows + rows_per_block - 1) // rows_per_block,
        q.stride(0),
        k.stride(0),
        yq.stride(0),
        sq.stride(0),
        yk.stride(0),
        float(eps_q),
        float(eps_k),
        float(amax_floor),
        fx.Stream(torch.cuda.current_stream(q.device)),
        specialization_key=q.device.index,
    )
    return yq, sq, yk
