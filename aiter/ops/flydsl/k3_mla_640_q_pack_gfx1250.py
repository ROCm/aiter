# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 pack of bf16 queries into fp8_k3_mla_640 records."""

from __future__ import annotations

import functools

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.quant import fused_mxfp8_quant as triton_quant

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.mla_gfx1250.k3_mla_640_q_pack import (
    NOPE,
    RECORD,
    RECORDS_PER_BLOCK,
    ROPE,
    make_k3_mla_640_q_pack_kernel,
)
from .kernels.tensor_shim import current_stream_arg


@functools.cache
def _launcher(device: int):
    """One for each *device*: a compiled kernel is loaded on one."""
    return make_k3_mla_640_q_pack_kernel()


def takes_k3_mla_640_q_pack(
    q_nope: torch.Tensor, q_pe: torch.Tensor, out: torch.Tensor | None = None
) -> bool:
    """Whether the kernel does this call."""
    if q_nope.dim() < 1 or q_nope.shape[-1] != NOPE or get_gfx_runtime() != "gfx1250":
        return False
    records = q_nope.numel() // NOPE
    if not 0 < records < 1 << 26 or q_pe.numel() != records * ROPE:
        return False
    if q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16:
        return False
    if not q_nope.is_contiguous() or q_nope.is_neg() or q_pe.is_neg():
        return False
    if not q_nope.is_cuda or q_nope.device != q_pe.device:
        return False
    if q_nope.device.index != torch.cuda.current_device() or q_nope.data_ptr() % 16:
        return False
    if out is None:
        return True
    if out.shape != (*q_nope.shape[:-1], RECORD) or out.dtype != torch.uint8:
        return False
    if not out.is_contiguous() or out.device != q_nope.device:
        return False
    # The output must not overlap an input: rows are packed in any order.
    begin, nope, rope = out.data_ptr(), q_nope.data_ptr(), q_pe.data_ptr()
    if begin % 16:
        return False
    end, size = begin + records * RECORD, records * ROPE
    if not q_pe.is_contiguous():
        size = 1 + sum((n - 1) * s for n, s in zip(q_pe.shape, q_pe.stride()))
    return (nope + records * NOPE * 2 <= begin or end <= nope) and (
        rope + size * 2 <= begin or end <= rope
    )


def k3_mla_640_q_pack(
    q_nope: torch.Tensor, q_pe: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Pack bf16 *q_nope* [..., 512] and *q_pe* [..., 64] into uint8 [..., 640] records:
    the call and the bytes of ``k3_mla_640_q_pack`` in
    aiter.ops.triton.quant.fused_mxfp8_quant, which still does the calls that do not fit
    here. Only the scale of 64 values that are all NaN can be another one."""
    if not takes_k3_mla_640_q_pack(q_nope, q_pe, out):
        return triton_quant.k3_mla_640_q_pack(q_nope, q_pe, out)
    records = q_nope.numel() // NOPE
    rope = q_pe.reshape(records, ROPE)
    if rope.stride(1) != 1 or rope.data_ptr() % 4 or rope.stride(0) % 2:
        # The kernel loads 4 bytes at a time.
        rope = rope.clone(memory_format=torch.contiguous_format)
    if out is None:
        shape = (*q_nope.shape[:-1], RECORD)
        out = torch.empty(shape, dtype=torch.uint8, device=q_nope.device)
    launch_preloaded(
        _launcher(q_nope.device.index),
        q_nope.data_ptr(),
        rope.data_ptr(),
        out.data_ptr(),
        2 * rope.stride(0),
        records,
        -(-records // RECORDS_PER_BLOCK),
        current_stream_arg(q_nope.device),
        owner="k3_mla_640_q_pack",
    )
    return out


def preload_k3_mla_640_q_pack() -> None:
    """Compile and load the kernel on the current device, so that a graph capture can
    launch it."""
    args = *[0] * 4, 1, 1, current_stream_arg()
    preload_launcher(_launcher(torch.cuda.current_device()), *args)
