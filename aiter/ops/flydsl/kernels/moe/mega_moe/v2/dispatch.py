# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""Dispatch helpers shared by the small- and large-input MegaMoEV2 kernels: wave
scans and the payload / GEMM1-output buffer geometry."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import T

from ....kernels_common import ceildiv

_BUFFER_OFFSET_ABI_BYTES = 1 << 32


@flyc.jit
def _wave_inclusive_scan_i32(value, lane):
    value_raw = value.ir_value()
    zero_raw = fx.Int32(0).ir_value()
    for shift, dpp in ((1, 0x111), (2, 0x112), (4, 0x114), (8, 0x118)):
        remote = fx.rocdl.update_dpp(T.i32, zero_raw, value_raw, dpp, 0xF, 0xF, True)
        value = (lane >= fx.Int32(shift)).select(value + fx.Int32(remote), value)
        value_raw = value.ir_value()
    source16 = (lane & fx.Int32(0x30)) - fx.Int32(1)
    remote16 = fx.rocdl.ds_bpermute(T.i32, source16 * fx.Int32(4), value)
    value = (lane >= fx.Int32(16)).select(value + fx.Int32(remote16), value)
    source32 = (lane & fx.Int32(0x30)) - fx.Int32(17)
    remote32 = fx.rocdl.ds_bpermute(T.i32, source32 * fx.Int32(4), value)
    return (lane >= fx.Int32(32)).select(value + fx.Int32(remote32), value)


@flyc.jit
def _wave_reduce_max_i32(value, lane):
    for distance in (1, 2, 4, 8, 16, 32):
        peer = fx.Int32(
            fx.rocdl.ds_bpermute(
                T.i32, (lane ^ fx.Int32(distance)) * fx.Int32(4), value
            )
        )
        value = (peer > value).select(peer, value)
    return value


@flyc.jit
def _increment_i32(buffer, index):
    buffer[index] = buffer[index] + fx.Int32(1)


def _dispatch_dtype(a_dtype: str) -> torch.dtype:
    """Payload row dtype of the GEMM1 A dtype (the GEMM1 output and GEMM2 stay FP8 for both, but for the small-input
    kernel's m31_full_a4w4)."""
    return torch.float4_e2m1fn_x2 if a_dtype == "fp4" else torch.float8_e4m3fn


def gemm1_output_nbytes(rows, inter_dim, a_dtype="fp8"):
    """Bytes of the GEMM1 output (FP8, or packed FP4) for ``rows`` routed rows and of its scale buffer."""
    out = rows * (inter_dim // 2 if a_dtype == "fp4" else inter_dim)
    prows = ceildiv(rows, 256) * 256
    pcols = ceildiv(inter_dim // 32, 8) * 8
    return out, prows * pcols + inter_dim


def gemm1_output_buffers(rows, inter_dim, device, a_dtype="fp8", arena=None):
    """GEMM1 output ``[rows, inter_dim]`` (FP8, or packed FP4) and its scale buffer.

    ``arena``: (output bytes, scale bytes) uint8 tensors to view instead of
    allocating, shared by routes whose calls never overlap.
    """
    out_bytes, osd_bytes = gemm1_output_nbytes(rows, inter_dim, a_dtype)
    if arena is None:
        out = torch.zeros(out_bytes, dtype=torch.uint8, device=device)
        osd = torch.zeros(osd_bytes, dtype=torch.uint8, device=device)
    else:
        if out_bytes > arena[0].numel() or osd_bytes > arena[1].numel():
            raise ValueError("the GEMM1 output arena is smaller than this route needs")
        out, osd = arena[0][:out_bytes], arena[1][:osd_bytes]
    out = out.view(rows, out_bytes // rows)
    return (
        out.view(torch.float4_e2m1fn_x2 if a_dtype == "fp4" else torch.float8_e4m3fn),
        osd,
    )


def _validate_dispatch_capacity(
    batch_size,
    npes,
    experts_per_rank,
    topk,
    tile_m,
    row_bytes,
    output_row_bytes,
    use_tile_resource,
):
    max_rows = npes * batch_size * topk + experts_per_rank * tile_m
    if not use_tile_resource and max_rows * row_bytes >= _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError(
            "MegaMoE dispatch payload exceeds the 32-bit buffer-resource ABI"
        )
    if (
        not use_tile_resource
        and max_rows * output_row_bytes >= _BUFFER_OFFSET_ABI_BYTES
    ):
        raise ValueError("MegaMoE GEMM1 output exceeds the 32-bit buffer-resource ABI")
