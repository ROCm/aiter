# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math


def check_head_size(op_name: str, head_size: int, kv_dtype: str) -> None:
    """Raise if the paged-attention kernels would drop part of ``head_size``.

    Mirrors the loop bounds in pa_kernels.cuh and pa.cuh (4 warps of 64 lanes):
    VHELOOP covers the output in steps of 64 dims, QKHELOOP covers Q x K in
    steps of 32 dims (16-bit KV) or 64 dims (fp8 KV) per head loop.
    """
    head_loop = math.ceil(head_size / 128)
    head_size_per_loop = math.ceil(head_size / head_loop)
    fp8_kv = kv_dtype == "uint8_t"
    qk_step = 64 if fp8_kv else 32

    out_dims = head_size // 64 * 64
    qk_dims = head_loop * (head_size_per_loop // qk_step * qk_step)
    if out_dims == head_size and qk_dims == head_size:
        return
    raise ValueError(
        f"{op_name}: head size {head_size} is not supported with "
        f"{'fp8' if fp8_kv else '16-bit'} KV cache; the kernel would compute "
        f"{out_dims} of {head_size} output dims "
        f"and use {qk_dims} of {head_size} dims in Q x K. Use "
        "aiter.ops.triton.attention.unified_attention instead"
    )
