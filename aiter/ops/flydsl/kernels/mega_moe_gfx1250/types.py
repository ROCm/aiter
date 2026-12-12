# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Private host-side types for the gfx1250 MegaMoE pipeline."""

from dataclasses import dataclass
from math import prod

import torch

# The MX combine wire, shared by the gemm2 scatter epilogue that writes it
# (mxfp4_preshuffle_gfx1250_tdm.py) and the reduce that reads it (combine.py).
# A slot is hidden/COMBINE_CHUNK chunks, each its fp8 or fp4 payload and then a
# COMBINE_SCALE_LINE line that starts with its e8m0 scales, one per
# COMBINE_SCALE_BLOCK features. The scales get a whole line because a remote
# write covering part of a cache line costs far more than its bytes.
#
# Chunks start cache-line aligned and the slot stride is a power of two; that
# must not slip. 256 is the smallest chunk whose payload is whole lines on every
# wire (fp4 128B, fp8 256B, bf16 512B) and whose scales are a whole dword.
COMBINE_SCALE_BLOCK = 32
COMBINE_CHUNK = 256
COMBINE_SCALE_LINE = 128


def combine_chunk_bytes(quant_bits: int) -> int:
    """Wire bytes of one chunk: its payload, then its scale line."""
    return COMBINE_CHUNK * quant_bits // 8 + COMBINE_SCALE_LINE


_DTYPE_INFO = {
    torch.int8: ("|i1", 1, None),
    torch.int16: ("<i2", 2, None),
    torch.int32: ("<i4", 4, None),
    torch.float32: ("<f4", 4, None),
    torch.bfloat16: ("<u1", 2, torch.bfloat16),
    # The quantizing wires: an fp8 payload views as fp8, an fp4 one as raw bytes
    # (its row width is in BYTES, not features), and both e8m0 scale rows are
    # bytes. Same byte-view-then-reinterpret shape as bf16, one byte per element.
    torch.uint8: ("|u1", 1, None),
    torch.float8_e4m3fn: ("<u1", 1, torch.float8_e4m3fn),
    torch.float8_e4m3fnuz: ("<u1", 1, torch.float8_e4m3fnuz),
}


class GpuPointerView:
    def __init__(self, pointer: int, shape, typestr: str):
        self.__cuda_array_interface__ = {
            "data": (pointer, False),
            "shape": tuple(shape),
            "strides": None,
            "typestr": typestr,
            "version": 3,
        }


def _from_gpu_ptr(pointer: int, shape, dtype: torch.dtype) -> torch.Tensor:
    try:
        typestr, element_size, reinterpret_dtype = _DTYPE_INFO[dtype]
    except KeyError as error:
        raise ValueError(f"unsupported GPU pointer dtype: {dtype}") from error

    device = torch.cuda.current_device()
    if reinterpret_dtype is not None:
        byte_view = GpuPointerView(pointer, (prod(shape) * element_size,), typestr)
        raw = torch.as_tensor(byte_view, device=f"cuda:{device}")
        return raw.view(reinterpret_dtype).reshape(shape)
    view = GpuPointerView(pointer, shape, typestr)
    return torch.as_tensor(view, device=f"cuda:{device}")


@dataclass(frozen=True, slots=True)
class Stage2ScatterContext:
    """Resources used by the GEMM2 P2P scatter epilogue.

    This object stays in Python. ``fused_moe`` unpacks it into schema-supported
    integers and a tensor before crossing the torch custom-op boundary.
    """

    arena_handle: int
    combine_input_offset: int
    slot_stride_bytes: int
    max_tokens_per_rank: int
    world_size: int
    source_token_map: torch.Tensor
    compact_layout: bool = False
    # Compact dispatch shipped one row per token per peer. The grouped GEMM
    # scatters those rows into expert order before GEMM1, then clears this flag
    # so GEMM1 does a contiguous load.
    compact_row_gather: bool = False
    compact_masked_m: torch.Tensor | None = None
    compact_psum: torch.Tensor | None = None
    compact_ep_rowmap: torch.Tensor | None = None
    compact_wire_row_stride: int = 0
    # This step's shape, not the arena's. The compact rows a forward actually
    # holds depend on what dispatch delivered, while the arena is sized once for
    # the worst case; a GEMM keyed off the arena runs the largest tuned tile and
    # a grid to match on every decode step. All three are python ints so a
    # captured graph keeps a static grid.
    #   recv_bound: recv-token upper bound, i.e. the CSV token bucket.
    #   align_m:    per-expert row alignment the plan wrote; a GEMM tile_m must
    #               divide it or a tile would straddle two experts.
    #   rows:       row upper bound for this step, bounding the GEMM grid.
    compact_recv_bound: int = 0
    compact_align_m: int = 0
    compact_rows: int = 0
    # Combine wire payload width in bits: 0 leaves it bf16, 8 and 4 make the
    # gemm2 epilogue quantize per 1x32 e8m0 before the P2P write and have
    # ep_combine_fused dequantize on the way out.
    combine_quant_bits: int = 0
    # The combine applies the norm and route weights, so GEMM2 scatters unweighted rows.
    post_norm_combine: bool = False
    # S1F (AITER_MEGA_S1F=1): a stand-in for the GEMM1 launch with the
    # signature of ``flydsl_grouped_gemm_a8w4_masked``; it runs the fused
    # dispatch + GEMM1 stage-1 kernel instead. None keeps the default GEMM1.
    stage1_gemm1: object = None
    # Actual source tokens in this step; unlike max_tokens_per_rank this is not
    # arena capacity. The live compact context restores it across the custom op.
    source_token_count: int = 0
    # Explicit BF16 physical storage ABI; origin route slots are unchanged.
    # Zero selects slot-major storage. Nonzero selects N-panel-major.
    combine_panel_elems: int = 0

    def __post_init__(self):
        if self.combine_quant_bits not in (0, 8, 4):
            raise ValueError(
                f"combine_quant_bits must be 0, 8 or 4, got {self.combine_quant_bits}"
            )
        if self.combine_panel_elems and (
            self.combine_panel_elems != 256
            or self.combine_quant_bits != 0
            or self.slot_stride_bytes % (2 * self.combine_panel_elems)
        ):
            raise ValueError("BF16 combine panels must divide the logical slot pitch")
        if self.compact_row_gather and not self.compact_layout:
            raise ValueError("compact_row_gather requires compact_layout")
        if self.arena_handle < 0:
            raise ValueError("arena_handle must be non-negative")
        if self.combine_input_offset < 0:
            raise ValueError("combine_input_offset must be non-negative")
        # fused_moe_'s custom-op schema rebuilds only the scalar scatter
        # fields before the grouped helper restores the live compact context.
        # Validate the dense pitch by its wire/arena geometry; compact_layout
        # is not available at that intermediate construction boundary.
        dense_ep4_bf16 = (
            self.combine_quant_bits == 0
            and self.world_size == 4
            and self.max_tokens_per_rank >= 4096
            and self.slot_stride_bytes == 14336
        )
        if self.slot_stride_bytes <= 0 or (
            self.slot_stride_bytes & (self.slot_stride_bytes - 1) and not dense_ep4_bf16
        ):
            raise ValueError(
                "slot_stride_bytes must be a positive power of two or the "
                "dense DSR1 EP4 BF16 pitch"
            )
        if self.max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive")
        if not 0 <= self.source_token_count <= self.max_tokens_per_rank:
            raise ValueError("source_token_count must fit max_tokens_per_rank")
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if (
            self.source_token_map.dtype != torch.int32
            or not self.source_token_map.is_contiguous()
        ):
            raise ValueError("source_token_map must be contiguous int32")
