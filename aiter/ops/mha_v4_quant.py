# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Quantization and packed-layout producers for MHA v4."""

from typing import Optional

import torch
import triton
from torch import Tensor

from aiter import dtypes
from aiter.jit.core import compile_ops
from aiter.ops.triton._triton_kernels.quant.sage_attention_quant import (
    mha_v4_per_tensor_amax_kernel,
    mha_v4_per_tensor_quant_kernel,
    mha_v4_per_tensor_scale_kernel,
    sage_quant_v_amax_finalize_kernel,
    sage_quant_v_amax_partial_kernel,
    sage_quant_v_kernel,
)
from aiter.ops.triton.quant.mxfp6_fmha_pack import (
    FP6_K_BUFFER_SLACK_BYTES,
    FP6_K_TILE_TOKENS,
    fp6_k_lds_order_views_from_raw,
    fp6_k_raw_buffer_sizes,
    pack_fp6_v_data_scale_views,
)
from aiter.ops.triton.quant.sage_attention_quant_wrappers import (
    FP4_V_BUFFER_SLACK_BYTES,
    FP4_V_PACKED_BYTES_PER_TOKEN,
    FP4_V_TILE_TOKENS,
    fp4_v_padded_sequence,
    fp4_v_raw_buffer_size,
)

MHA_V4_LOG2E = 1.4426950408889634
MHA_V4_PER_TENSOR_BLOCK_SIZE = 8192
MHA_V4_MXFP4_V_TILE_TOKENS = FP4_V_TILE_TOKENS
MHA_V4_MXFP4_V_PACKED_ROW_BYTES = FP4_V_PACKED_BYTES_PER_TOKEN
MHA_V4_MXFP4_V_SCALE_TILE_BYTES = 512
# One E8M0 scale per 32 contracted elements, which is what lets a descale shape name the head dim.
MHA_V4_MX_BLOCK_ELEMENTS = 32
MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES = FP4_V_BUFFER_SLACK_BYTES
# Kernels speculatively gather the overlapping final K-scale dword, and the 64x64 sparse kernels
# gather V scales through a raw pointer that reads up to 256 bytes past the last tile. Keep those
# reads mapped and zero without changing either scale tensor's logical shape. The dense and
# 256-row kernels bound their V-scale gather with a buffer descriptor; the launcher requires this
# slack on the 64x64 rows only.
MHA_V4_MXFP4_K_SCALE_SLACK_BYTES = 4
MHA_V4_MXFP4_V_SCALE_SLACK_BYTES = 1024
# The ASM Q-scale gather is an unguarded global load covering a whole 256-row query tile, so a
# partial final tile addresses rows past the logical sequence.
MHA_V4_QUERY_TILE_ROWS = 256
# K scales are gathered per KV tile with a two-tile producer lead, so the last tiles address rows
# past the sequence even when it is already tile-aligned.
MHA_V4_KV_TILE_ROWS = 128
MHA_V4_KV_SCALE_LOOKAHEAD_ROWS = 2 * MHA_V4_KV_TILE_ROWS
MHA_V4_MXFP6_V_TILE_TOKENS = 128
MHA_V4_MXFP6_V_PACKED_ROW_BYTES = 96
MHA_V4_MXFP6_V_TILE_BYTES = MHA_V4_MXFP6_V_TILE_TOKENS * MHA_V4_MXFP6_V_PACKED_ROW_BYTES
MHA_V4_MXFP6_V_SCALE_TILE_BYTES = 512
MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES = 256
# The 64x64 FP6-P sparse and Sol-Attn kernels gather V scales through a raw pointer with no record
# bound, which reads up to 256 bytes past the last tile of the last (batch, head). A pooled V is
# small enough for that read to leave its allocation, so it has to land on zeroed slack. The
# launcher requires this slack on those rows, as for MXFP4.
MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES = 1024


def mha_v4_q_multiplier(softmax_scale: float) -> float:
    """Return the Q multiplier expected by the MX attention quantizers."""
    return softmax_scale * MHA_V4_LOG2E


@compile_ops("module_mha_v4_quant", fc_name="rotate_activation_hd128", develop=True)
def _rotate_activation_hd128(
    out: Tensor, input: Tensor, mean: Tensor, partial_amax: Tensor
) -> None:
    """Apply normalized Walsh-Hadamard rotation to contiguous hd128 rows."""


def _or_empty(input: Tensor, mean: Optional[Tensor]) -> Tensor:  # noqa: UP045
    """The quantizer kernels read an empty tensor as "no K mean"."""
    return input.new_empty((0,), dtype=torch.float32) if mean is None else mean


def rotate_activation_hd128(
    out: Tensor,
    input: Tensor,
    mean: Optional[Tensor] = None,  # noqa: UP045
    partial_amax: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    """Rotate hd128 rows, first subtracting a (batch, heads, 128) fp32 `mean` when given.

    Pass `partial_amax` to have the kernel also emit a per-block amax of the rotated values,
    which saves a per-tensor quantizer the full extra read its own amax pass would cost.
    """
    _rotate_activation_hd128(
        out, input, _or_empty(input, mean), _or_empty(input, partial_amax)
    )


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp8_quant(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    multiplier: float,
    mean: Tensor,
) -> None:
    """Apply hd128 Walsh-Hadamard rotation and quantize directly to MXFP8."""


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp8_quant_k_hd256(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    mean: Tensor,
) -> None:
    """Rotate a [b, s, 2h, 128] half-head view of hd256 K into MXFP8 64-token K records."""


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp6_quant(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    multiplier: float,
) -> None:
    """Apply hd128 Walsh-Hadamard rotation and pack directly to MXFP6 E2M3."""


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp6_quant_k(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    mean: Tensor,
    head_split: int = 1,
) -> None:
    """Rotate and pack hd128 K directly into the MXFP6 LDS-order buffers.

    `head_split` 2 writes the hd256 layout from a [b, s, 2h, 128] half-head view.
    """


@compile_ops("module_mha_v4_quant", develop=True)
def _quantize_v_mxfp6_fp6_p_hip(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    head_split: int = 1,
) -> None:
    """Pack V in the contraction order required by an FP6 P operand."""


@compile_ops("module_mha_v4_quant", develop=True)
def _quantize_v_mxfp6_fp6_p_fp8_hip(
    out: Tensor,
    scale: Tensor,
    fp8_out: Tensor,
    fp8_exponent: Tensor,
    input: Tensor,
) -> None:
    """hd128 _quantize_v_mxfp6_fp6_p_hip that also writes FP8 V over power-of-two channel scales."""


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp4_quant(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    multiplier: float,
) -> None:
    """Apply hd128 Walsh-Hadamard rotation and pack directly to MXFP4 E2M1."""


@compile_ops("module_mha_v4_quant", develop=True)
def rotate_activation_mxfp4_quant_k(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    mean: Tensor,
    head_split: int = 1,
) -> None:
    """Apply hd128 Walsh-Hadamard rotation and pack K in the MXFP4 ASM tile order.

    `head_split` splits the head axis into (heads // head_split, head_split) and places the inner
    index inside the tile axis; hd256 passes 2 to get its interleaved tile order directly.
    """


@compile_ops("module_mha_v4_quant", develop=True)
def _quantize_v_mxfp4_hip(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    head_split: int = 1,
) -> None:
    """Pack V into the canonical column-major MXFP4 order."""


@compile_ops("module_mha_v4_quant", develop=True)
def _quantize_v_mxfp4_fp6_p_hip(
    out: Tensor,
    scale: Tensor,
    input: Tensor,
    head_split: int = 1,
) -> None:
    """Pack MXFP4 V in the contraction order required by an FP6 P operand."""


@compile_ops("module_mha_v4_quant", develop=True)
def _quantize_v_mxfp4_fp6_p_fp8_hip(
    out: Tensor,
    scale: Tensor,
    fp8_out: Tensor,
    fp8_exponent: Tensor,
    input: Tensor,
) -> None:
    """hd128 _quantize_v_mxfp4_fp6_p_hip that also writes FP8 V over power-of-two channel scales."""


def _validate_bshd_hd128(input: Tensor, operation: str) -> tuple[int, int, int, int]:
    if input.dim() != 4 or not input.is_contiguous():
        raise ValueError(f"{operation} requires a contiguous BSHD input")
    if input.shape[-1] != 128:
        raise ValueError(
            f"{operation} is packed for head dimension 128, got {input.shape[-1]}"
        )
    return input.shape


# vec_size(16) * warp(64) / dim(128); must track the hd128 rotate kernel's m_block.
MHA_V4_ROTATE_ROWS_PER_BLOCK = 8


def _quantize_per_tensor(
    input: Tensor,
    output_dtype: torch.dtype,
    dtype_max: float,
    clip: float,
    partial: Optional[Tensor] = None,  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Quantize to a single scale. `partial` supplies precomputed per-block amaxes."""
    if not input.is_contiguous():
        raise ValueError("MHA v4 per-tensor quantization requires contiguous input")
    numel = input.numel()
    blocks = triton.cdiv(numel, MHA_V4_PER_TENSOR_BLOCK_SIZE)
    scale = input.new_empty((1,), dtype=torch.float32)
    output = input.new_empty(input.shape, dtype=output_dtype)
    if partial is None:
        partial = input.new_empty((blocks,), dtype=torch.float32)
        mha_v4_per_tensor_amax_kernel[(blocks,)](
            input,
            partial,
            numel,
            BLOCK_SIZE=MHA_V4_PER_TENSOR_BLOCK_SIZE,
            num_warps=8,
        )
        scale_block = triton.next_power_of_2(blocks)
        mha_v4_per_tensor_scale_kernel[(1,)](
            partial,
            scale,
            blocks,
            dtype_max=dtype_max / clip,
            BLOCK_SIZE=scale_block,
            num_warps=8,
        )
    else:
        # The rotate kernel emits one partial per 8-row block, far more than the per-tensor amax
        # kernel would, so a single-program Triton reduction over them would need an unusable
        # BLOCK_SIZE. torch reduces the small fp32 vector instead.
        # An all-zero tensor must yield scale 1.0, not 0 (which would make the quantized
        # data NaN) and not an epsilon; this matches the Triton scale kernel's contract.
        amax = partial.amax()
        scale.copy_(
            torch.where(amax > 0, amax / (dtype_max / clip), amax.new_ones(())).view(1)
        )
    mha_v4_per_tensor_quant_kernel[(blocks,)](
        input,
        output,
        scale,
        numel,
        IS_INT8=output_dtype == torch.int8,
        BLOCK_SIZE=MHA_V4_PER_TENSOR_BLOCK_SIZE,
        num_warps=8,
    )
    return output, scale


@torch.library.custom_op("aiter::mha_v4_quantize_int8_v2", mutates_args=())
def quantize_int8(input: Tensor, clip: float = 1.0) -> tuple[Tensor, Tensor]:
    """Per-tensor quantize a contiguous tensor to INT8 and return its scale."""
    return _quantize_per_tensor(input, torch.int8, 127.0, clip)


@quantize_int8.register_fake
def _quantize_int8_fake(input: Tensor, clip: float = 1.0) -> tuple[Tensor, Tensor]:
    del clip
    return input.new_empty(input.shape, dtype=torch.int8), input.new_empty(
        (1,), dtype=torch.float32
    )


@torch.library.custom_op("aiter::mha_v4_quantize_fp8", mutates_args=())
def quantize_fp8(input: Tensor) -> tuple[Tensor, Tensor]:
    """Per-tensor quantize a contiguous tensor to native FP8 and return its scale."""
    return _quantize_per_tensor(input, dtypes.fp8, torch.finfo(dtypes.fp8).max, 1.0)


@quantize_fp8.register_fake
def _quantize_fp8_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    return input.new_empty(input.shape, dtype=dtypes.fp8), input.new_empty(
        (1,), dtype=torch.float32
    )


# The sample is summed in chunks of rows, and their count fixes the order of the fp32 sums. It
# follows the sequence and the head dimension, never the batch, so a sequence gets the same mean
# in any batch. The count allows 16 passes of the moments kernel per chunk, whose 256 threads cover
# 2048 / head_dim rows per pass, for a sample of sample_rows rows; the sample can hold nearly twice
# that, so a chunk is 16 to 32 passes: a few heads still spread over the GPU, without many short
# blocks at a large batch.
_K_SMOOTH_CHUNK_PASSES = 16
_K_SMOOTH_PASS_ELEMENTS = 2048


@compile_ops("module_mha_v4_quant", develop=True)
def _k_smooth_mean_hip(
    out: Tensor,
    partial: Tensor,
    input: Tensor,
    sample_rows: int,
    min_common: float,
) -> None:
    """Write the gated K mean of BSHD `input` into `out`; `partial` is the chunk workspace."""


@torch.library.custom_op("aiter::mha_v4_k_smooth_mean", mutates_args=())
def k_smooth_mean(k: Tensor, sample_rows: int, min_common: float) -> Tensor:
    """Gated per-(batch, head, channel) mean of BSHD `k` over every max(1, S // sample_rows)-th row.

    Returns fp32 [B, H, D]: the sample mean where its squared norm exceeds min_common**2 times
    the mean squared row norm, zeros elsewhere.
    """
    # The HIP op's own checks abort the process, so bad arguments are refused here.
    if k.dim() != 4 or not k.is_cuda:
        raise ValueError("K smoothing requires a BSHD input on a GPU")
    if k.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"K smoothing requires a BF16 or FP16 input, got {k.dtype}")
    if k.shape[-1] not in (64, 128, 256):
        raise ValueError(
            f"K smoothing supports head dimension 64, 128 or 256, got {k.shape[-1]}"
        )
    if k.stride(-1) != 1:
        raise ValueError("K smoothing requires a contiguous last dimension")
    if sample_rows <= 0:
        raise ValueError(
            f"K smoothing requires positive sample_rows, got {sample_rows}"
        )
    batch, sequence, heads, head_dim = k.shape
    mean = k.new_empty((batch, heads, head_dim), dtype=torch.float32)
    if sequence == 0 or batch * heads == 0:
        return mean.zero_()
    chunk_rows = _K_SMOOTH_CHUNK_PASSES * _K_SMOOTH_PASS_ELEMENTS // head_dim
    chunks = -(-min(sequence, sample_rows) // chunk_rows)
    partial = k.new_empty((batch * heads, chunks, head_dim + 1), dtype=torch.float32)
    # The develop bridge passes the current device's stream; make that K's device.
    with torch.cuda.device(k.device):
        _k_smooth_mean_hip(mean, partial, k, sample_rows, min_common)
    return mean


@k_smooth_mean.register_fake
def _k_smooth_mean_fake(k: Tensor, sample_rows: int, min_common: float) -> Tensor:
    del sample_rows, min_common
    return k.new_empty((k.shape[0], k.shape[2], k.shape[3]), dtype=torch.float32)


def quantize_fp8_rotated(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate hd128 rows, optionally removing `mean` first, then per-tensor FP8 quantize.

    The rotation kernel emits the amax as it goes, so this costs two passes over the tensor
    rather than three.
    """
    if input.shape[-1] != 128 or not input.is_contiguous():
        raise ValueError("rotated FP8 quantization requires contiguous hd128 input")
    rotated = torch.empty_like(input)
    blocks = triton.cdiv(input.numel() // 128, MHA_V4_ROTATE_ROWS_PER_BLOCK)
    partial = input.new_empty((blocks,), dtype=torch.float32)
    rotate_activation_hd128(rotated, input, mean, partial)
    return _quantize_per_tensor(
        rotated, dtypes.fp8, torch.finfo(dtypes.fp8).max, 1.0, partial
    )


def quantize_fp8_under_scale(
    input: Tensor,
    scale: Tensor,
    rotate: bool = False,
    mean: Optional[Tensor] = None,  # noqa: UP045
) -> Tensor:
    """FP8-quantize `input` under an existing per-tensor `scale`, for values a kernel descales
    with another tensor's scale, such as Sol^3's pooled K and V.

    `rotate` first applies quantize_fp8_rotated's rotation, less `mean`, so block means of K land
    in the basis of its rotated codes. Means never exceed the amax that set the scale.
    """
    if not input.is_contiguous():
        raise ValueError(
            "FP8 quantization under a given scale requires contiguous input"
        )
    if rotate:
        if input.shape[-1] != 128:
            raise ValueError("rotated FP8 quantization requires hd128 input")
        rotated = torch.empty_like(input)
        rotate_activation_hd128(rotated, input, mean)
        input = rotated
    elif mean is not None:
        raise ValueError("mean is removed ahead of the rotation; it needs rotate=True")
    numel = input.numel()
    output = input.new_empty(input.shape, dtype=dtypes.fp8)
    mha_v4_per_tensor_quant_kernel[(triton.cdiv(numel, MHA_V4_PER_TENSOR_BLOCK_SIZE),)](
        input,
        output,
        scale,
        numel,
        IS_INT8=False,
        BLOCK_SIZE=MHA_V4_PER_TENSOR_BLOCK_SIZE,
        num_warps=8,
    )
    return output


def quantize_int8_under_scale(input: Tensor, scale: Tensor) -> Tensor:
    """INT8-quantize `input` under an existing per-tensor `scale`, as quantize_fp8_under_scale
    does for FP8, for Sol^3's pooled INT8 K. Means never exceed the amax that set the scale.
    """
    if not input.is_contiguous():
        raise ValueError(
            "INT8 quantization under a given scale requires contiguous input"
        )
    numel = input.numel()
    output = input.new_empty(input.shape, dtype=torch.int8)
    mha_v4_per_tensor_quant_kernel[(triton.cdiv(numel, MHA_V4_PER_TENSOR_BLOCK_SIZE),)](
        input,
        output,
        scale,
        numel,
        IS_INT8=True,
        BLOCK_SIZE=MHA_V4_PER_TENSOR_BLOCK_SIZE,
        num_warps=8,
    )
    return output


def block_scale_storage(
    input: Tensor,
    batch: int,
    sequence: int,
    heads: int,
    blocks: int,
    tile_rows: int,
    lookahead_rows: int = 0,
    extra: int = 0,
) -> Tensor:
    """Allocate a per-row E8M0 scale view backed by padded gather rows.

    The ASM kernels gather scales with unguarded global loads that address every
    row of a tile, plus any producer lookahead, so the final tiles read past the
    logical sequence. Keep those reads inside mapped, zeroed memory without
    changing the tensor's logical shape or strides.
    """
    elements = batch * sequence * heads * blocks
    padded = -(-sequence // tile_rows) * tile_rows + lookahead_rows
    slack = (padded - sequence) * heads * blocks + extra
    storage = input.new_empty((elements + slack,), dtype=torch.uint8)
    storage[elements:].zero_()
    return storage[:elements].view(batch, sequence, heads, blocks)


def query_block_scale(
    input: Tensor, batch: int, sequence: int, heads: int, blocks: int
) -> Tensor:
    """Per-row Q-scale view backed by a padded 256-row query tile."""
    return block_scale_storage(
        input, batch, sequence, heads, blocks, MHA_V4_QUERY_TILE_ROWS
    )


def _plain_block_scale(input: Tensor) -> Tensor:
    """One E8M0 scale per 32-element block, without the gather padding.

    Used where the consumer addresses scales within the logical sequence, and by the fakes, which
    only have to agree on shape and dtype.
    """
    batch, sequence, heads, head_dim = input.shape
    return input.new_empty((batch, sequence, heads, head_dim // 32), dtype=torch.uint8)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp8_q", mutates_args=())
def quantize_mxfp8_q(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and quantize hd128 BSHD Q to MXFP8 data and E8M0 block scales."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(input, "MXFP8 quantization")
    quantized = input.new_empty(input.shape, dtype=dtypes.fp8)
    scale = query_block_scale(input, batch, sequence, heads, head_dim // 32)
    rotate_activation_mxfp8_quant(
        quantized, scale, input, multiplier, _or_empty(input, None)
    )
    return quantized, scale


@quantize_mxfp8_q.register_fake
def _quantize_mxfp8_q_fake(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    del multiplier
    return input.new_empty(input.shape, dtype=dtypes.fp8), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp8_k", mutates_args=())
def quantize_mxfp8_k(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and quantize hd128 BSHD K to MXFP8 data and E8M0 block scales."""
    _validate_bshd_hd128(input, "MXFP8 K quantization")
    quantized = input.new_empty(input.shape, dtype=dtypes.fp8)
    scale = _plain_block_scale(input)
    rotate_activation_mxfp8_quant(quantized, scale, input, 1.0, _or_empty(input, mean))
    return quantized, scale


@quantize_mxfp8_k.register_fake
def _quantize_mxfp8_k_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    return input.new_empty(input.shape, dtype=dtypes.fp8), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp4", mutates_args=())
def quantize_mxfp4_q(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd128 BSHD Q as MXFP4 data with E8M0 block scales."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(input, "MXFP4 quantization")
    quantized = input.new_empty(
        (batch, sequence, heads, head_dim // 2), dtype=torch.uint8
    )
    scale = query_block_scale(input, batch, sequence, heads, head_dim // 32)
    rotate_activation_mxfp4_quant(quantized, scale, input, multiplier)
    return quantized, scale


@quantize_mxfp4_q.register_fake
def _quantize_mxfp4_q_fake(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    del multiplier
    batch, sequence, heads, head_dim = input.shape
    return input.new_empty(
        (batch, sequence, heads, head_dim // 2), dtype=torch.uint8
    ), _plain_block_scale(input)


def mxfp4_k_raw_buffer_size(batch: int, sequence: int, heads: int) -> int:
    """Return bytes for the coalesced MXFP4 K backing buffer."""
    tiles = (sequence + 127) // 128
    return batch * heads * tiles * 8192


def mxfp4_v_tiles(sequence: int) -> int:
    """Return the number of 128-token MXFP4 V tiles."""
    return (sequence + MHA_V4_MXFP4_V_TILE_TOKENS - 1) // MHA_V4_MXFP4_V_TILE_TOKENS


def mxfp4_v_padded_sequence(sequence: int) -> int:
    """Round a V sequence length up to the 128-token MXFP4 packing tile."""
    return fp4_v_padded_sequence(sequence)


def mxfp4_v_raw_buffer_size(batch: int, sequence: int, heads: int) -> int:
    """Return bytes for the packed MXFP4 V buffer, including view slack."""
    return fp4_v_raw_buffer_size(batch, sequence, heads)


def mxfp6_v_tiles(sequence: int) -> int:
    """Return the number of 128-token MXFP6 V tiles."""
    return (sequence + MHA_V4_MXFP6_V_TILE_TOKENS - 1) // MHA_V4_MXFP6_V_TILE_TOKENS


def mxfp6_v_padded_sequence(sequence: int) -> int:
    """Round a V sequence length up to the 128-token MXFP6 packing tile."""
    return mxfp6_v_tiles(sequence) * MHA_V4_MXFP6_V_TILE_TOKENS


def mxfp6_v_raw_buffer_size(batch: int, sequence: int, heads: int) -> int:
    """Return bytes for the packed MXFP6 V buffer, including view slack."""
    return (
        batch
        * heads
        * mxfp6_v_padded_sequence(sequence)
        * MHA_V4_MXFP6_V_PACKED_ROW_BYTES
        + MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES
    )


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp4_k_raw", mutates_args=())
def quantize_mxfp4_k(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd128 BSHD K into the coalesced MXFP4 ASM layout."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(
        input, "MXFP4 K quantization"
    )
    raw = input.new_empty(
        (mxfp4_k_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    scale = block_scale_storage(
        input,
        batch,
        sequence,
        heads,
        head_dim // 32,
        MHA_V4_KV_TILE_ROWS,
        lookahead_rows=MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
        extra=MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
    )
    rotate_activation_mxfp4_quant_k(raw, scale, input, _or_empty(input, mean))
    return raw, scale


@quantize_mxfp4_k.register_fake
def _quantize_mxfp4_k_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, head_dim = input.shape
    scale_elements = batch * sequence * heads * (head_dim // 32)
    scale_storage = input.new_empty(
        (scale_elements + MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    return input.new_empty(
        (mxfp4_k_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    ), scale_storage[:scale_elements].view(batch, sequence, heads, head_dim // 32)


def mxfp4_k_view(raw: Tensor, scale: Tensor) -> Tensor:
    """Rebuild the logical MXFP4 K view from its contiguous backing buffer.

    The scale names the head dim: one E8M0 byte per 32 contracted elements.
    """
    batch, sequence, heads, blocks = scale.shape
    row_bytes = blocks * MHA_V4_MX_BLOCK_ELEMENTS // 2
    tiles = (sequence + MHA_V4_KV_TILE_ROWS - 1) // MHA_V4_KV_TILE_ROWS
    head_stride = tiles * MHA_V4_KV_TILE_ROWS * row_bytes
    return torch.as_strided(
        raw,
        (batch, sequence, heads, row_bytes),
        (heads * head_stride, row_bytes, head_stride, 1),
    )


def mxfp6_k_view(
    raw: Tensor,
    scale_raw: Tensor,
    batch: int,
    sequence: int,
    heads: int,
) -> tuple[Tensor, Tensor]:
    """Rebuild the logical MXFP6 K and scale views from raw backing buffers."""
    return fp6_k_lds_order_views_from_raw(raw, scale_raw, batch, sequence, heads)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp6_q", mutates_args=())
def quantize_mxfp6_q(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd128 BSHD Q as MXFP6 E2M3 with E8M0 block scales."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(
        input, "MXFP6 E2M3 Q quantization"
    )
    quantized = input.new_empty(
        (batch, sequence, heads, head_dim // 32 * 24), dtype=torch.uint8
    )
    scale = query_block_scale(input, batch, sequence, heads, head_dim // 32)
    rotate_activation_mxfp6_quant(quantized, scale, input, multiplier)
    return quantized, scale


@quantize_mxfp6_q.register_fake
def _quantize_mxfp6_q_fake(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    del multiplier
    batch, sequence, heads, head_dim = input.shape
    return input.new_empty(
        (batch, sequence, heads, head_dim // 32 * 24), dtype=torch.uint8
    ), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp6_k_raw", mutates_args=())
def quantize_mxfp6_k(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd128 BSHD K into raw MXFP6 ASM data and scale buffers."""
    batch, sequence, heads, _ = _validate_bshd_hd128(input, "MXFP6 E2M3 K quantization")
    data_size, scale_size = fp6_k_raw_buffer_sizes(batch, sequence, heads)
    raw = input.new_empty((data_size,), dtype=torch.uint8)
    scale_raw = input.new_empty((scale_size,), dtype=torch.uint8)
    rotate_activation_mxfp6_quant_k(raw, scale_raw, input, _or_empty(input, mean))
    return raw, scale_raw


@quantize_mxfp6_k.register_fake
def _quantize_mxfp6_k_raw_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    data_size, scale_size = fp6_k_raw_buffer_sizes(batch, sequence, heads)
    return input.new_empty((data_size,), dtype=torch.uint8), input.new_empty(
        (scale_size,), dtype=torch.uint8
    )


def _v_fp8_channel_scale(
    partial: Tensor, batch: int, heads: int, power_of_two: bool
) -> tuple[Tensor, Optional[Tensor]]:  # noqa: UP045
    """V's FP32 per-(batch, head, channel) FP8 scale from its (batch * heads, blocks, head_dim)
    partial channel |max|, plus the uint8 biased exponent when rounded up to a power of two.
    """
    _, blocks, head_dim = partial.shape
    scale = partial.new_empty((batch, heads, head_dim))
    exponent = (
        partial.new_empty((batch, heads, head_dim), dtype=torch.uint8)
        if power_of_two
        else None
    )
    sage_quant_v_amax_finalize_kernel[(triton.cdiv(head_dim, 32), batch * heads)](
        partial,
        scale,
        blocks,
        D=head_dim,
        FP8_MAX=torch.finfo(dtypes.fp8).max,
        BLOCK_N=triton.next_power_of_2(blocks),
        BLOCK_D=32,
        V_Exponent=exponent,
        POW2=power_of_two,
        num_warps=4,
    )
    return scale, exponent


def _quantize_v_fp8_per_channel(
    input: Tensor, power_of_two: bool
) -> tuple[Tensor, Tensor, Optional[Tensor]]:  # noqa: UP045
    """FP8 V with one FP32 scale per channel, optionally rounded up to a power of two, in which
    case the third result is its uint8 biased exponent; None otherwise."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(input, "FP8 V quantization")
    scale_block_k = 256
    scale_blocks = triton.cdiv(sequence, scale_block_k)
    partial = input.new_empty(
        (batch * heads, scale_blocks, head_dim), dtype=torch.float32
    )
    sage_quant_v_amax_partial_kernel[(batch * heads * scale_blocks,)](
        input,
        partial,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        sequence,
        heads,
        scale_blocks,
        D=head_dim,
        BLOCK_K=scale_block_k,
        num_warps=8,
    )
    scale, exponent = _v_fp8_channel_scale(partial, batch, heads, power_of_two)
    block_k = 64
    blocks = triton.cdiv(sequence, block_k)
    quantized = torch.empty_like(input, dtype=dtypes.fp8)
    sage_quant_v_kernel[(batch * heads * blocks,)](
        input,
        quantized,
        scale,
        input.stride(0),
        input.stride(2),
        input.stride(1),
        input.stride(3),
        quantized.stride(0),
        quantized.stride(2),
        quantized.stride(1),
        quantized.stride(3),
        scale.stride(0),
        scale.stride(1),
        batch,
        heads,
        blocks,
        sequence,
        D=head_dim,
        BLK_K=block_k,
        num_stages=3,
        num_warps=8,
    )
    return quantized, scale, exponent


@torch.library.custom_op("aiter::mha_v4_quantize_v_fp8", mutates_args=())
def quantize_v_fp8(input: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize hd128 BSHD V to FP8 with one FP32 scale per channel."""
    quantized, scale, _ = _quantize_v_fp8_per_channel(input, power_of_two=False)
    return quantized, scale


@quantize_v_fp8.register_fake
def _quantize_v_fp8_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, _, heads, head_dim = input.shape
    return input.new_empty(input.shape, dtype=dtypes.fp8), input.new_empty(
        (batch, heads, head_dim), dtype=torch.float32
    )


@torch.library.custom_op("aiter::mha_v4_quantize_v_fp8_e8m0", mutates_args=())
def quantize_v_fp8_e8m0(input: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize hd128 BSHD V to FP8 with one E8M0 scale per (batch, head, channel).

    A power-of-two per-channel scale is an MX block scale that happens to be the same for every
    block of keys, so a value MFMA can take it as such over keys gathered from anywhere in the
    sequence. Sol^3's MXFP6 token pass reads V this way. Returns the FP8 BSHD tensor and the uint8
    [batch, heads, head_dim] biased exponents.
    """
    quantized, _, exponent = _quantize_v_fp8_per_channel(input, power_of_two=True)
    return quantized, exponent


@quantize_v_fp8_e8m0.register_fake
def _quantize_v_fp8_e8m0_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, _, heads, head_dim = input.shape
    return input.new_empty(input.shape, dtype=dtypes.fp8), input.new_empty(
        (batch, heads, head_dim), dtype=torch.uint8
    )


def _mxfp4_v_buffers(
    input: Tensor, batch: int, sequence: int, heads: int
) -> tuple[Tensor, Tensor]:
    """Allocate the MXFP4 V payload plus a scale view backed by the gather's lookahead tiles."""
    tiles = mxfp4_v_tiles(sequence)
    raw = input.new_empty(
        (mxfp4_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    elements = batch * heads * tiles * MHA_V4_MXFP4_V_SCALE_TILE_BYTES
    storage = input.new_empty(
        (elements + MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    storage[elements:].zero_()
    scale = storage[:elements].view(
        batch, heads, tiles * MHA_V4_MXFP4_V_SCALE_TILE_BYTES
    )
    return raw, scale


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp4_fp6_p_raw", mutates_args=())
def quantize_v_mxfp4_fp6_p(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack MXFP4 V in the token order consumed by the FP6-P kernels."""
    batch, sequence, heads, _ = _validate_bshd_hd128(
        input, "MXFP4 V-for-FP6-P quantization"
    )
    raw, scale = _mxfp4_v_buffers(input, batch, sequence, heads)
    _quantize_v_mxfp4_fp6_p_hip(raw, scale, input)
    return raw, scale


@quantize_v_mxfp4_fp6_p.register_fake
def _quantize_v_mxfp4_fp6_p_raw_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    return _mxfp4_v_buffers(input, batch, sequence, heads)


def _check_v_block_absmax(block_absmax: Tensor, batch: int, heads: int) -> None:
    if block_absmax.dim() != 3 or block_absmax.shape[0] != batch * heads:
        raise ValueError(
            f"block_absmax must be (batch * heads, blocks, 128), got {tuple(block_absmax.shape)}"
        )


@torch.library.custom_op(
    "aiter::mha_v4_quantize_v_mxfp4_fp6_p_fp8_e8m0", mutates_args=()
)
def quantize_v_mxfp4_fp6_p_fp8_e8m0(
    input: Tensor, block_absmax: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """quantize_v_mxfp4_fp6_p and quantize_v_fp8_e8m0 from one read of V.

    `block_absmax` is as for quantize_v_mxfp6_fp6_p_fp8_e8m0. Returns the MXFP4 payload and
    scale, then the FP8 V and its exponents, each as its own op returns them.
    """
    batch, sequence, heads, _ = _validate_bshd_hd128(
        input, "FP6-P MXFP4 plus FP8 V quantization"
    )
    _check_v_block_absmax(block_absmax, batch, heads)
    _, exponent = _v_fp8_channel_scale(block_absmax, batch, heads, power_of_two=True)
    raw, scale = _mxfp4_v_buffers(input, batch, sequence, heads)
    fp8 = torch.empty_like(input, dtype=dtypes.fp8)
    _quantize_v_mxfp4_fp6_p_fp8_hip(raw, scale, fp8, exponent, input)
    return raw, scale, fp8, exponent


@quantize_v_mxfp4_fp6_p_fp8_e8m0.register_fake
def _quantize_v_mxfp4_fp6_p_fp8_e8m0_fake(
    input: Tensor, block_absmax: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    raw, scale = _quantize_v_mxfp4_fp6_p_raw_fake(input)
    fp8, exponent = _quantize_v_fp8_e8m0_fake(input)
    return raw, scale, fp8, exponent


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp6", mutates_args=())
def quantize_v_mxfp6(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack hd128 BSHD V into MXFP6 data and E8M0 scale views."""
    _validate_bshd_hd128(input, "MXFP6 V quantization")
    return pack_fp6_v_data_scale_views(input)


@quantize_v_mxfp6.register_fake
def _quantize_v_mxfp6_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, head_dim = input.shape
    tiles = mxfp6_v_tiles(sequence)
    head_stride = tiles * MHA_V4_MXFP6_V_TILE_BYTES
    raw = input.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    quantized = torch.as_strided(
        raw,
        (batch, sequence, heads, head_dim),
        (heads * head_stride, MHA_V4_MXFP6_V_PACKED_ROW_BYTES, head_stride, 1),
    )
    return quantized, input.new_empty(
        (batch, heads, tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES), dtype=torch.uint8
    )


def _mxfp6_fp6_p_v_scale(input: Tensor, batch: int, heads: int, tiles: int) -> Tensor:
    elements = batch * heads * tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES
    storage = input.new_empty(
        (elements + MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    storage[elements:].zero_()
    return storage[:elements].view(
        batch, heads, tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES
    )


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp6_fp6_p", mutates_args=())
def quantize_v_mxfp6_fp6_p(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack MXFP6 V in the contraction order required by an FP6 P operand."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(
        input, "FP6-P MXFP6 V quantization"
    )
    tiles = mxfp6_v_tiles(sequence)
    head_stride = tiles * MHA_V4_MXFP6_V_TILE_BYTES
    raw = input.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    scale = _mxfp6_fp6_p_v_scale(input, batch, heads, tiles)
    _quantize_v_mxfp6_fp6_p_hip(raw, scale, input)
    quantized = torch.as_strided(
        raw,
        (batch, sequence, heads, head_dim),
        (heads * head_stride, MHA_V4_MXFP6_V_PACKED_ROW_BYTES, head_stride, 1),
    )
    return quantized, scale


@quantize_v_mxfp6_fp6_p.register_fake
def _quantize_v_mxfp6_fp6_p_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    quantized, _ = _quantize_v_mxfp6_fake(input)
    return quantized, _mxfp6_fp6_p_v_scale(input, batch, heads, mxfp6_v_tiles(sequence))


@torch.library.custom_op(
    "aiter::mha_v4_quantize_v_mxfp6_fp6_p_fp8_e8m0", mutates_args=()
)
def quantize_v_mxfp6_fp6_p_fp8_e8m0(
    input: Tensor, block_absmax: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """quantize_v_mxfp6_fp6_p and quantize_v_fp8_e8m0 from one read of V.

    `block_absmax` is V's (batch * heads, blocks, 128) fp32 per-block channel |max| over any
    split of the sequence, for example the one sol_attn_pool writes while pooling V. Returns the
    MXFP6 data and scale, then the FP8 V and its exponents, each as its own op returns them.
    """
    batch, sequence, heads, _ = _validate_bshd_hd128(
        input, "FP6-P MXFP6 plus FP8 V quantization"
    )
    _check_v_block_absmax(block_absmax, batch, heads)
    _, exponent = _v_fp8_channel_scale(block_absmax, batch, heads, power_of_two=True)
    tiles = mxfp6_v_tiles(sequence)
    head_stride = tiles * MHA_V4_MXFP6_V_TILE_BYTES
    raw = input.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    scale = _mxfp6_fp6_p_v_scale(input, batch, heads, tiles)
    fp8 = torch.empty_like(input, dtype=dtypes.fp8)
    _quantize_v_mxfp6_fp6_p_fp8_hip(raw, scale, fp8, exponent, input)
    quantized = torch.as_strided(
        raw,
        (batch, sequence, heads, input.shape[3]),
        (heads * head_stride, MHA_V4_MXFP6_V_PACKED_ROW_BYTES, head_stride, 1),
    )
    return quantized, scale, fp8, exponent


@quantize_v_mxfp6_fp6_p_fp8_e8m0.register_fake
def _quantize_v_mxfp6_fp6_p_fp8_e8m0_fake(
    input: Tensor, block_absmax: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    quantized, scale = _quantize_v_mxfp6_fp6_p_fake(input)
    fp8, exponent = _quantize_v_fp8_e8m0_fake(input)
    return quantized, scale, fp8, exponent


def mxfp4_v_view(raw: Tensor, scale: Tensor, sequence: int) -> Tensor:
    """Rebuild the logical MXFP4 V view from its contiguous backing buffer.

    The last axis is the LOGICAL head dim while the row stride is the packed one. The scale image
    is one E8M0 byte per 32 elements over the padded sequence, which is what names the head dim.
    """
    batch, heads, scale_bytes = scale.shape
    padded_sequence = mxfp4_v_padded_sequence(sequence)
    head_dim = scale_bytes * MHA_V4_MX_BLOCK_ELEMENTS // padded_sequence
    row_bytes = head_dim // 2
    return torch.as_strided(
        raw,
        (batch, sequence, heads, head_dim),
        (
            heads * padded_sequence * row_bytes,
            row_bytes,
            padded_sequence * row_bytes,
            1,
        ),
    )


# ---- hd256 MXFP4 ---------------------------------------------------------------------------
# hd256 reuses the hd128 producers on a [b, s, 2h, 128] view and permutes the result. Every hd256
# layout is a permutation of the hd128 one -- both tile the SAME 16-byte lane slots, 128 tokens by
# 4 chunks against 64 tokens by 8 -- so this is exact and needs no second HIP kernel. The Hadamard
# then acts block-diagonally over the two halves, which is still orthogonal, so Q.K^T is unchanged
# and the two halves are decorrelated independently rather than jointly.
MHA_V4_HD256 = 256
MHA_V4_MXFP4_TILE_BYTES = MHA_V4_MXFP4_V_TILE_TOKENS * MHA_V4_MXFP4_V_PACKED_ROW_BYTES


def mxfp4_producer_tiles(sequence: int) -> int:
    """Number of 128-token tiles the MXFP4 K and V producers emit."""
    return (sequence + MHA_V4_KV_TILE_ROWS - 1) // MHA_V4_KV_TILE_ROWS


def _validate_bshd_hd256(input: Tensor, operation: str) -> tuple[int, int, int, int]:
    if input.dim() != 4 or not input.is_contiguous():
        raise ValueError(f"{operation} requires a contiguous BSHD input")
    if input.shape[-1] != MHA_V4_HD256:
        raise ValueError(
            f"{operation} is packed for head dimension {MHA_V4_HD256}, got {input.shape[-1]}"
        )
    return input.shape


def _hd256_half_heads(input: Tensor) -> Tensor:
    """View [b, s, h, 256] as the [b, s, 2h, 128] the hd128 producers accept."""
    batch, sequence, heads, head_dim = input.shape
    return input.reshape(batch, sequence, heads * 2, head_dim // 2)


# Custom ops, like their hd128 counterparts: the buffers below are deliberately larger than their
# logical extent, and inlining these into a compiled graph lets the allocation be shrunk to what
# the traced code reads. The kernels then gather past the end of a tile. Keep the boundary.
@torch.library.custom_op("aiter::mha_v4_quantize_mxfp4_q_hd256", mutates_args=())
def quantize_mxfp4_q_hd256(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd256 BSHD Q as MXFP4 data with E8M0 block scales."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP4 Q quantization"
    )
    quantized, scale = quantize_mxfp4_q(_hd256_half_heads(input), multiplier)
    # Both are pure reshapes, so the scale keeps whatever storage the hd128 producer gave it.
    return (
        quantized.reshape(batch, sequence, heads, MHA_V4_HD256 // 2),
        scale.reshape(batch, sequence, heads, MHA_V4_HD256 // 32),
    )


@quantize_mxfp4_q_hd256.register_fake
def _quantize_mxfp4_q_hd256_fake(
    input: Tensor, multiplier: float
) -> tuple[Tensor, Tensor]:
    del multiplier
    batch, sequence, heads, _ = input.shape
    return input.new_empty(
        (batch, sequence, heads, MHA_V4_HD256 // 2), dtype=torch.uint8
    ), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp4_k_hd256", mutates_args=())
def quantize_mxfp4_k_hd256(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd256 BSHD K into the coalesced MXFP4 ASM layout."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP4 K quantization"
    )
    half_heads = _hd256_half_heads(input)
    half_mean = (
        None if mean is None else mean.reshape(batch, heads * 2, MHA_V4_HD256 // 2)
    )
    blocks = MHA_V4_HD256 // 32
    raw = input.new_empty(
        (mxfp4_k_raw_buffer_size(batch, sequence, heads * 2),), dtype=torch.uint8
    )
    # The scale image is head-major over the logical head, so hd128's is already hd256's: half h
    # of head j is blocks [4h, 4h+4) of row j, which is what a (.., heads, 8) view reads.
    scale = block_scale_storage(
        input,
        batch,
        sequence,
        heads,
        blocks,
        MHA_V4_KV_TILE_ROWS,
        lookahead_rows=MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
        extra=MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
    )
    rotate_activation_mxfp4_quant_k(
        raw, scale, half_heads, _or_empty(input, half_mean), 2
    )
    return raw, scale


@quantize_mxfp4_k_hd256.register_fake
def _quantize_mxfp4_k_hd256_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    del mean
    batch, sequence, heads, _ = input.shape
    blocks = MHA_V4_HD256 // 32
    tiles = mxfp4_producer_tiles(sequence)
    data = input.new_empty(
        (batch * heads * tiles * MHA_V4_KV_TILE_ROWS * (MHA_V4_HD256 // 2),),
        dtype=torch.uint8,
    )
    scale = block_scale_storage(
        input,
        batch,
        sequence,
        heads,
        blocks,
        MHA_V4_KV_TILE_ROWS,
        lookahead_rows=MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
        extra=MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
    )
    return data, scale


def _mxfp4_v_hd256_sizes(batch: int, sequence: int, heads: int) -> tuple[int, int, int]:
    """(data payload, data allocation, scale elements) for an hd256 MXFP4 V buffer.

    The real op and its fake both size their buffers here: a fake that under-allocates would let
    a compiled graph hand the kernel a shorter buffer than eager does.
    """
    tiles = mxfp4_producer_tiles(sequence)
    payload = batch * heads * 2 * tiles * MHA_V4_MXFP4_TILE_BYTES
    # mxfp4_v_view's last axis is the LOGICAL head dim over PACKED rows, so its final element
    # reaches half a row past the payload.
    allocation = payload + MHA_V4_HD256 // 2
    elements = batch * heads * 2 * tiles * MHA_V4_MXFP4_V_SCALE_TILE_BYTES
    return payload, allocation, elements


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp4_fp6_p_hd256", mutates_args=())
def quantize_v_mxfp4_fp6_p_hd256(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack hd256 MXFP4 V in the token order consumed by the FP6-P kernel."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP4 V-for-FP6-P quantization"
    )
    tiles = mxfp4_producer_tiles(sequence)
    payload, allocation, elements = _mxfp4_v_hd256_sizes(batch, sequence, heads)

    hd256_raw = input.new_empty((allocation,), dtype=torch.uint8)
    hd256_raw[payload:].zero_()
    storage = input.new_empty(
        (elements + MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    storage[elements:].zero_()
    _quantize_v_mxfp4_fp6_p_hip(hd256_raw, storage, _hd256_half_heads(input), 2)
    hd256_scale = storage[:elements].view(
        batch, heads, 2 * tiles * MHA_V4_MXFP4_V_SCALE_TILE_BYTES
    )
    return hd256_raw, hd256_scale


@quantize_v_mxfp4_fp6_p_hd256.register_fake
def _quantize_v_mxfp4_fp6_p_hd256_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    tiles = mxfp4_producer_tiles(sequence)
    _, allocation, elements = _mxfp4_v_hd256_sizes(batch, sequence, heads)
    data = input.new_empty((allocation,), dtype=torch.uint8)
    storage = input.new_empty(
        (elements + MHA_V4_MXFP4_V_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    scale = storage[:elements].view(
        batch, heads, 2 * tiles * MHA_V4_MXFP4_V_SCALE_TILE_BYTES
    )
    return data, scale


# ---- hd256 MXFP6 ---------------------------------------------------------------------------
# Same half-head reuse as hd256 MXFP4: the hd128 HIP packers take head_split=2 and write the hd256
# code object's 64-token records directly, each the two half-heads' blocks of one 64-token tile.
MHA_V4_MXFP6_HD256_K_TILE_TOKENS = 64
# Per 64-token tile: C0 8 KiB, C1 4 KiB, then the 1 KiB lane-major K-scale tail.
MHA_V4_MXFP6_HD256_K_TILE_BYTES = 13312
MHA_V4_MXFP6_HD256_K_ROW_BYTES = (
    MHA_V4_MXFP6_HD256_K_TILE_BYTES // MHA_V4_MXFP6_HD256_K_TILE_TOKENS
)
MHA_V4_MXFP6_HD256_V_TILE_BYTES = 2 * MHA_V4_MXFP6_V_TILE_BYTES
MHA_V4_MXFP6_HD256_V_SCALE_TILE_BYTES = 2 * MHA_V4_MXFP6_V_SCALE_TILE_BYTES


def _fp6_producer_tiles(sequence: int) -> int:
    return (sequence + FP6_K_TILE_TOKENS - 1) // FP6_K_TILE_TOKENS


def _mxfp6_hd256_k_sizes(batch: int, sequence: int, heads: int) -> tuple[int, int]:
    """(data payload, data allocation) for an hd256 MXFP6 K buffer."""
    tiles = _fp6_producer_tiles(sequence)
    payload = batch * heads * 2 * tiles * MHA_V4_MXFP6_HD256_K_TILE_BYTES
    return payload, payload + FP6_K_BUFFER_SLACK_BYTES


def _mxfp6_hd256_v_sizes(batch: int, sequence: int, heads: int) -> tuple[int, int]:
    """(data payload, data allocation) for an hd256 MXFP6 V buffer."""
    payload = batch * heads * mxfp6_v_tiles(sequence) * MHA_V4_MXFP6_HD256_V_TILE_BYTES
    return payload, payload + MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES


def _mxfp6_hd256_v_view(raw: Tensor, batch: int, sequence: int, heads: int) -> Tensor:
    head_stride = mxfp6_v_tiles(sequence) * MHA_V4_MXFP6_HD256_V_TILE_BYTES
    return torch.as_strided(
        raw,
        (batch, sequence, heads, MHA_V4_HD256),
        (heads * head_stride, 2 * MHA_V4_MXFP6_V_PACKED_ROW_BYTES, head_stride, 1),
    )


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp6_q_hd256", mutates_args=())
def quantize_mxfp6_q_hd256(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd256 BSHD Q as MXFP6 E2M3 with E8M0 block scales."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP6 E2M3 Q quantization"
    )
    quantized, scale = quantize_mxfp6_q(_hd256_half_heads(input), multiplier)
    return (
        quantized.reshape(batch, sequence, heads, MHA_V4_HD256 // 32 * 24),
        scale.reshape(batch, sequence, heads, MHA_V4_HD256 // 32),
    )


@quantize_mxfp6_q_hd256.register_fake
def _quantize_mxfp6_q_hd256_fake(
    input: Tensor, multiplier: float
) -> tuple[Tensor, Tensor]:
    del multiplier
    batch, sequence, heads, _ = input.shape
    return input.new_empty(
        (batch, sequence, heads, MHA_V4_HD256 // 32 * 24), dtype=torch.uint8
    ), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp6_k_hd256_raw", mutates_args=())
def quantize_mxfp6_k_hd256(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and pack hd256 BSHD K into raw MXFP6 ASM data and scale buffers."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP6 E2M3 K quantization"
    )
    half_mean = (
        None if mean is None else mean.reshape(batch, heads * 2, MHA_V4_HD256 // 2)
    )
    payload, allocation = _mxfp6_hd256_k_sizes(batch, sequence, heads)
    raw = input.new_empty((allocation,), dtype=torch.uint8)
    raw[payload:].zero_()
    # The scale buffer is head-major over the logical head, so hd128's is already hd256's.
    _, scale_size = fp6_k_raw_buffer_sizes(batch, sequence, heads * 2)
    scale_raw = input.new_empty((scale_size,), dtype=torch.uint8)
    rotate_activation_mxfp6_quant_k(
        raw, scale_raw, _hd256_half_heads(input), _or_empty(input, half_mean), 2
    )
    return raw, scale_raw


@quantize_mxfp6_k_hd256.register_fake
def _quantize_mxfp6_k_hd256_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    del mean
    batch, sequence, heads, _ = input.shape
    _, allocation = _mxfp6_hd256_k_sizes(batch, sequence, heads)
    _, scale_size = fp6_k_raw_buffer_sizes(batch, sequence, heads * 2)
    return input.new_empty((allocation,), dtype=torch.uint8), input.new_empty(
        (scale_size,), dtype=torch.uint8
    )


def mxfp6_k_view_hd256(
    raw: Tensor,
    scale_raw: Tensor,
    batch: int,
    sequence: int,
    heads: int,
) -> tuple[Tensor, Tensor]:
    """Rebuild the logical hd256 MXFP6 K and scale views from raw backing buffers."""
    head_stride = 2 * _fp6_producer_tiles(sequence) * MHA_V4_MXFP6_HD256_K_TILE_BYTES
    k_view = raw.as_strided(
        (batch, sequence, heads, MHA_V4_HD256 // 32 * 24),
        (heads * head_stride, MHA_V4_MXFP6_HD256_K_ROW_BYTES, head_stride, 1),
    )
    blocks = MHA_V4_HD256 // 32
    scale = scale_raw[: batch * sequence * heads * blocks].view(
        batch, sequence, heads, blocks
    )
    return k_view, scale


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp6_fp6_p_hd256", mutates_args=())
def quantize_v_mxfp6_fp6_p_hd256(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack hd256 MXFP6 V in the contraction order required by an FP6 P operand."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 FP6-P MXFP6 V quantization"
    )
    tiles = mxfp6_v_tiles(sequence)
    # The packer zeroes the slack itself, as it does for hd128.
    _, allocation = _mxfp6_hd256_v_sizes(batch, sequence, heads)
    raw = input.new_empty((allocation,), dtype=torch.uint8)
    scale = input.new_empty(
        (batch, heads, tiles * MHA_V4_MXFP6_HD256_V_SCALE_TILE_BYTES), dtype=torch.uint8
    )
    _quantize_v_mxfp6_fp6_p_hip(raw, scale, _hd256_half_heads(input), 2)
    return _mxfp6_hd256_v_view(raw, batch, sequence, heads), scale


@quantize_v_mxfp6_fp6_p_hd256.register_fake
def _quantize_v_mxfp6_fp6_p_hd256_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    _, allocation = _mxfp6_hd256_v_sizes(batch, sequence, heads)
    raw = input.new_empty((allocation,), dtype=torch.uint8)
    return _mxfp6_hd256_v_view(raw, batch, sequence, heads), input.new_empty(
        (batch, heads, mxfp6_v_tiles(sequence) * MHA_V4_MXFP6_HD256_V_SCALE_TILE_BYTES),
        dtype=torch.uint8,
    )


# ---- hd256 MXFP8 ---------------------------------------------------------------------------
# Q and V stay natural BSHD (Q from the hd128 producer on half-heads). K is one record per 64-token
# tile: C0 and C1, 8 KiB each, one 1 KiB block per (MFMA head half, 32-token subtile), 16 bytes per
# lane; then hd256 MXFP6's 1 KiB K-scale tail. Lane hi*32 + token of block (half, n) holds channels
# half*64 + hi*16 + [0, 16) in C0 and the same +32 in C1: an FP8 operand's dwords 0-3 and 4-7, since
# its E8M0 block b is dwords 4b..4b+3 of both lane halves, not lane half b.
MHA_V4_MXFP8_HD256_K_TILE_TOKENS = 64
MHA_V4_MXFP8_HD256_K_DATA_BYTES = MHA_V4_MXFP8_HD256_K_TILE_TOKENS * MHA_V4_HD256
MHA_V4_MXFP8_HD256_K_TILE_BYTES = MHA_V4_MXFP8_HD256_K_DATA_BYTES + 1024
MHA_V4_MXFP8_HD256_K_ROW_BYTES = (
    MHA_V4_MXFP8_HD256_K_TILE_BYTES // MHA_V4_MXFP8_HD256_K_TILE_TOKENS
)


def mxfp8_hd256_k_tiles(sequence: int) -> int:
    """Number of 64-token records in an hd256 MXFP8 K head."""
    return (
        sequence + MHA_V4_MXFP8_HD256_K_TILE_TOKENS - 1
    ) // MHA_V4_MXFP8_HD256_K_TILE_TOKENS


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp8_q_hd256", mutates_args=())
def quantize_mxfp8_q_hd256(input: Tensor, multiplier: float) -> tuple[Tensor, Tensor]:
    """Rotate and quantize hd256 BSHD Q to MXFP8 data and E8M0 block scales."""
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP8 Q quantization"
    )
    quantized, scale = quantize_mxfp8_q(_hd256_half_heads(input), multiplier)
    # Pure reshapes, so the scale keeps the query-tile padding the hd128 producer gave it.
    return (
        quantized.reshape(batch, sequence, heads, MHA_V4_HD256),
        scale.reshape(batch, sequence, heads, MHA_V4_HD256 // 32),
    )


@quantize_mxfp8_q_hd256.register_fake
def _quantize_mxfp8_q_hd256_fake(
    input: Tensor, multiplier: float
) -> tuple[Tensor, Tensor]:
    del multiplier
    return input.new_empty(input.shape, dtype=dtypes.fp8), _plain_block_scale(input)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp8_k_hd256_raw", mutates_args=())
def quantize_mxfp8_k_hd256(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    """Rotate and quantize hd256 BSHD K into raw MXFP8 ASM records plus its E8M0 block scales.

    The scales also ride inside the records, which is where the kernel reads them; the separate
    [b, s, h, 8] tensor is what the launcher validates. View the records with mxfp8_k_view_hd256.
    """
    batch, sequence, heads, _ = _validate_bshd_hd256(
        input, "hd256 MXFP8 K quantization"
    )
    half_mean = (
        None if mean is None else mean.reshape(batch, heads * 2, MHA_V4_HD256 // 2)
    )
    tiles = mxfp8_hd256_k_tiles(sequence)
    records = input.new_empty(
        (batch, heads, tiles, MHA_V4_MXFP8_HD256_K_TILE_BYTES), dtype=torch.uint8
    )
    if sequence % MHA_V4_MXFP8_HD256_K_TILE_TOKENS:
        # The kernel masks tokens past the sequence; zero bytes keep them finite.
        records[:, :, -1].zero_()
    records = records.view(-1).view(dtypes.fp8)
    scale = _plain_block_scale(input)
    rotate_activation_mxfp8_quant_k_hd256(
        records, scale, _hd256_half_heads(input), _or_empty(input, half_mean)
    )
    return records, scale


@quantize_mxfp8_k_hd256.register_fake
def _quantize_mxfp8_k_hd256_fake(
    input: Tensor, mean: Optional[Tensor] = None  # noqa: UP045
) -> tuple[Tensor, Tensor]:
    del mean
    batch, sequence, heads, _ = input.shape
    size = (
        batch * heads * mxfp8_hd256_k_tiles(sequence) * MHA_V4_MXFP8_HD256_K_TILE_BYTES
    )
    return input.new_empty((size,), dtype=dtypes.fp8), _plain_block_scale(input)


def mxfp8_k_view_hd256(
    records: Tensor, batch: int, sequence: int, heads: int
) -> Tensor:
    """BSHD view of hd256 MXFP8 K records: token stride is a record's bytes per token."""
    head_stride = mxfp8_hd256_k_tiles(sequence) * MHA_V4_MXFP8_HD256_K_TILE_BYTES
    return records.as_strided(
        (batch, sequence, heads, MHA_V4_HD256),
        (heads * head_stride, MHA_V4_MXFP8_HD256_K_ROW_BYTES, head_stride, 1),
    )
