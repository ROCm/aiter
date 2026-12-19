# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Quantization and packed-layout producers for MHA v4."""

from typing import Optional

import torch
import triton
from torch import Tensor

from aiter import dtypes
from aiter.jit.core import compile_ops
from aiter.jit.utils.chip_info import get_gfx_runtime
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


def _k_smooth_mean_chunks(sequence: int, sample_rows: int, head_dim: int) -> int:
    """How many chunks k_smooth_mean sums the sample of one (batch, head) in."""
    chunk_rows = _K_SMOOTH_CHUNK_PASSES * _K_SMOOTH_PASS_ELEMENTS // head_dim
    return -(-min(sequence, sample_rows) // chunk_rows)


def _k_smooth_mean_partial(k: Tensor, sample_rows: int) -> Tensor:
    """The chunk workspace of k_smooth_mean for BSHD `k`."""
    batch, sequence, heads, head_dim = k.shape
    chunks = _k_smooth_mean_chunks(sequence, sample_rows, head_dim)
    return k.new_empty((batch * heads, chunks, head_dim + 1), dtype=torch.float32)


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
    partial = _k_smooth_mean_partial(k, sample_rows)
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
    storage, elements = _block_scale_buffer(
        input, batch, sequence, heads, blocks, tile_rows, lookahead_rows, extra
    )
    storage[elements:].zero_()
    return storage[:elements].view(batch, sequence, heads, blocks)


def _block_scale_buffer(
    input: Tensor,
    batch: int,
    sequence: int,
    heads: int,
    blocks: int,
    tile_rows: int,
    lookahead_rows: int = 0,
    extra: int = 0,
) -> tuple[Tensor, int]:
    """block_scale_storage's uninitialised buffer and its count of logical scale bytes."""
    elements = batch * sequence * heads * blocks
    padded = -(-sequence // tile_rows) * tile_rows + lookahead_rows
    slack = (padded - sequence) * heads * blocks + extra
    return input.new_empty((elements + slack,), dtype=torch.uint8), elements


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


@compile_ops("module_mha_v4_quant", develop=True)
def _mxfp8_quant_chain_hip(
    q_out: Tensor,
    q_scale: Tensor,
    k_out: Tensor,
    k_scale: Tensor,
    v_out: Tensor,
    v_scale: Tensor,
    k_mean: Tensor,
    k_partial: Tensor,
    v_partial: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
    dtype_max: float,
) -> None:
    """Write MHA v4's MXFP8 hd128 operands and K mean in three launches."""


# The quantize chains' launches: blocks of 256 threads, and Q and K rotated 32 rows per block
# (kChainThreads and kChainRotRows in mha_v4_quant.cu).
_QUANT_CHAIN_THREADS = 256
_QUANT_CHAIN_ROTATE_ROWS = 32


def _mxfp8_quant_chain_grid_fits(bh: int, sequence: int, sample_rows: int) -> bool:
    """Whether each of the chain's three launches stays within HSA's 32-bit count of work-items.

    The chain outgrows it at sizes where every stock launch still fits: from 16.3 million rows
    at sequence 1, where the gate launch adds a block per (batch, head) to Q's rotate blocks, to
    358 million at long sequences, where the kv launch is V's blocks plus K's rotate blocks.
    So it also keeps the rows below the launcher's limit of 2^31.
    """
    rows = bh * sequence
    chunks = _k_smooth_mean_chunks(sequence, sample_rows, 128)
    v_blocks = -(-rows * 128 // MHA_V4_PER_TENSOR_BLOCK_SIZE)
    rotate_blocks = -(-rows // _QUANT_CHAIN_ROTATE_ROWS)
    blocks = max(
        bh * chunks + v_blocks, bh + 1 + rotate_blocks, v_blocks + rotate_blocks
    )
    return blocks * _QUANT_CHAIN_THREADS < 2**32


def _quant_chain_operands_fit(
    q: Tensor, k: Tensor, v: Tensor, sample_rows: int
) -> bool:
    """The conditions both quantize chains put on their operands, the ones their launchers check
    (check_quant_chain_operands in mha_v4_quant.cu), except the size of their launches.
    """
    return (
        q.dim() == 4
        and q.shape[-1] == 128
        and q.shape == k.shape == v.shape
        and q.numel() > 0
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype
        and q.is_cuda
        and q.device == k.device == v.device
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and sample_rows > 0
        # The launcher's arch check aborts the process rather than raising.
        and get_gfx_runtime() == "gfx950"
    )


def mxfp8_quant_chain_applies(
    q: Tensor, k: Tensor, v: Tensor, sample_rows: int
) -> bool:
    """Whether quantize_mxfp8_qkv takes these operands: contiguous BSHD hd128 Q, K and V of one
    shape, 16-bit dtype and GPU, on gfx950, at a size whose launches fit the grid."""
    return _quant_chain_operands_fit(
        q, k, v, sample_rows
    ) and _mxfp8_quant_chain_grid_fits(q.shape[0] * q.shape[2], q.shape[1], sample_rows)


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp8_qkv", mutates_args=())
def quantize_mxfp8_qkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """MXFP8 hd128 operands for MHA v4 in three launches: what k_smooth_mean(k), quantize_fp8(v),
    quantize_mxfp8_q(q) and quantize_mxfp8_k(k, mean) return in seven or eight.

    Returns (q, q_scale, k, k_scale, v, v_scale, k_mean), bit for bit those calls' results for
    finite inputs whose largest |v| is above about 5.4e-33. Below that, quantize_fp8's Triton
    kernels keep subnormal V values and scales, which these kernels flush, so bytes can differ.
    Raises ValueError for what mxfp8_quant_chain_applies refuses.
    """
    if not mxfp8_quant_chain_applies(q, k, v, sample_rows):
        raise ValueError(
            "quantize_mxfp8_qkv takes contiguous hd128 BSHD bf16 or fp16 Q, K and V of one "
            "shape on one gfx950 GPU, at a size whose launches fit the grid"
        )
    if v.data_ptr() % 16:
        # The fused V blocks load 16 bytes at a time; an unaligned view takes the stock calls.
        k_mean = k_smooth_mean(k, sample_rows, min_common)
        v_out, v_scale = quantize_fp8(v)
        q_out, q_scale = quantize_mxfp8_q(q, multiplier)
        k_out, k_scale = quantize_mxfp8_k(k, k_mean)
        return q_out, q_scale, k_out, k_scale, v_out, v_scale, k_mean
    batch, sequence, heads, head_dim = q.shape
    blocks = head_dim // 32
    q_storage, elements = _block_scale_buffer(
        q, batch, sequence, heads, blocks, MHA_V4_QUERY_TILE_ROWS
    )
    q_out = q.new_empty(q.shape, dtype=dtypes.fp8)
    k_out = k.new_empty(k.shape, dtype=dtypes.fp8)
    v_out = v.new_empty(v.shape, dtype=dtypes.fp8)
    k_scale = _plain_block_scale(k)
    v_scale = v.new_empty((1,), dtype=torch.float32)
    k_mean = k.new_empty((batch, heads, head_dim), dtype=torch.float32)
    v_partial = v.new_empty(
        (triton.cdiv(v.numel(), MHA_V4_PER_TENSOR_BLOCK_SIZE),), dtype=torch.float32
    )
    # The develop bridge passes the current device's stream; make that the operands' device.
    with torch.cuda.device(q.device):
        _mxfp8_quant_chain_hip(
            q_out,
            q_storage,
            k_out,
            k_scale,
            v_out,
            v_scale,
            k_mean,
            _k_smooth_mean_partial(k, sample_rows),
            v_partial,
            q,
            k,
            v,
            multiplier,
            sample_rows,
            min_common,
            torch.finfo(dtypes.fp8).max,
        )
    q_scale = q_storage[:elements].view(batch, sequence, heads, blocks)
    return q_out, q_scale, k_out, k_scale, v_out, v_scale, k_mean


@quantize_mxfp8_qkv.register_fake
def _quantize_mxfp8_qkv_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    del multiplier, sample_rows, min_common
    return (
        *_quantize_mxfp8_q_fake(q, 1.0),
        *_quantize_mxfp8_k_fake(k),
        *_quantize_fp8_fake(v),
        _k_smooth_mean_fake(k, 1, 0.0),
    )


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


@torch.library.custom_op("aiter::mha_v4_quantize_v_fp8", mutates_args=())
def quantize_v_fp8(input: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize hd128 BSHD V to FP8 with one FP32 scale per channel."""
    batch, sequence, heads, head_dim = _validate_bshd_hd128(input, "FP8 V quantization")
    fp8_max = torch.finfo(dtypes.fp8).max
    scale_block_k = 256
    scale_blocks = triton.cdiv(sequence, scale_block_k)
    scale_reduce_block = triton.next_power_of_2(scale_blocks)
    partial = input.new_empty(
        (batch * heads, scale_blocks, head_dim), dtype=torch.float32
    )
    scale = input.new_empty((batch, heads, head_dim), dtype=torch.float32)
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
    sage_quant_v_amax_finalize_kernel[(triton.cdiv(head_dim, 32), batch * heads)](
        partial,
        scale,
        scale_blocks,
        D=head_dim,
        FP8_MAX=fp8_max,
        BLOCK_N=scale_reduce_block,
        BLOCK_D=32,
        num_warps=4,
    )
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
    return quantized, scale


@quantize_v_fp8.register_fake
def _quantize_v_fp8_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, _, heads, head_dim = input.shape
    return input.new_empty(input.shape, dtype=dtypes.fp8), input.new_empty(
        (batch, heads, head_dim), dtype=torch.float32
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


@torch.library.custom_op("aiter::mha_v4_quantize_v_mxfp6", mutates_args=())
def quantize_v_mxfp6(input: Tensor) -> tuple[Tensor, Tensor]:
    """Pack hd128 BSHD V into MXFP6 data and E8M0 scale views."""
    _validate_bshd_hd128(input, "MXFP6 V quantization")
    return pack_fp6_v_data_scale_views(input)


def _mxfp6_v_view(
    raw: Tensor, batch: int, sequence: int, heads: int, head_dim: int
) -> Tensor:
    """The logical [B, S, H, head_dim] view over a raw hd128 MXFP6 V buffer of 96-byte rows."""
    head_stride = mxfp6_v_tiles(sequence) * MHA_V4_MXFP6_V_TILE_BYTES
    return torch.as_strided(
        raw,
        (batch, sequence, heads, head_dim),
        (heads * head_stride, MHA_V4_MXFP6_V_PACKED_ROW_BYTES, head_stride, 1),
    )


@quantize_v_mxfp6.register_fake
def _quantize_v_mxfp6_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, head_dim = input.shape
    tiles = mxfp6_v_tiles(sequence)
    raw = input.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    return _mxfp6_v_view(raw, batch, sequence, heads, head_dim), input.new_empty(
        (batch, heads, tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES), dtype=torch.uint8
    )


def _mxfp6_fp6_p_v_scale_buffer(
    input: Tensor, batch: int, heads: int, tiles: int
) -> tuple[Tensor, int]:
    """_mxfp6_fp6_p_v_scale's uninitialised storage and its count of logical scale bytes."""
    elements = batch * heads * tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES
    storage = input.new_empty(
        (elements + MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES,), dtype=torch.uint8
    )
    return storage, elements


def _mxfp6_fp6_p_v_scale(input: Tensor, batch: int, heads: int, tiles: int) -> Tensor:
    storage, elements = _mxfp6_fp6_p_v_scale_buffer(input, batch, heads, tiles)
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
    raw = input.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    scale = _mxfp6_fp6_p_v_scale(input, batch, heads, tiles)
    _quantize_v_mxfp6_fp6_p_hip(raw, scale, input)
    return _mxfp6_v_view(raw, batch, sequence, heads, head_dim), scale


@quantize_v_mxfp6_fp6_p.register_fake
def _quantize_v_mxfp6_fp6_p_fake(input: Tensor) -> tuple[Tensor, Tensor]:
    batch, sequence, heads, _ = input.shape
    quantized, _ = _quantize_v_mxfp6_fake(input)
    return quantized, _mxfp6_fp6_p_v_scale(input, batch, heads, mxfp6_v_tiles(sequence))


@compile_ops("module_mha_v4_quant", develop=True)
def _mxfp6_quant_chain_hip(
    q_out: Tensor,
    q_scale: Tensor,
    k_out: Tensor,
    k_scale: Tensor,
    v_out: Tensor,
    v_scale: Tensor,
    k_mean: Tensor,
    k_partial: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
) -> None:
    """Write MHA v4's MXFP6 hd128 operands and K mean in two launches."""


# The chain's K blocks read their rows `heads` apart through one 32-bit buffer
# (kMxfp6ChainMaxHeads), and it zeroes slack and pad tokens in at most 64 blocks
# (kMxfp6ChainMaxFillBlocks).
_MXFP6_CHAIN_MAX_HEADS = 2**20
_MXFP6_CHAIN_MAX_FILL_BLOCKS = 64


def _mxfp6_quant_chain_fits(
    batch: int, sequence: int, heads: int, sample_rows: int
) -> bool:
    """Whether the MXFP6 chain's launcher takes this size: at most 2^20 heads, and each of its
    two launches within HSA's 32-bit count of work-items.

    The stats launch is the K moments, the fill blocks and V's 2 blocks per (batch, head, tile);
    the kq launch is K's blocks of 32 tokens per (batch, head), then Q's blocks of 32 rows. The
    bound also keeps the rows below the launcher's limit of 2^31.
    """
    bh = batch * heads
    tiles = mxfp6_v_tiles(sequence)
    q_slack_words = (
        -(-sequence // MHA_V4_QUERY_TILE_ROWS) * MHA_V4_QUERY_TILE_ROWS - sequence
    ) * heads
    fill_items = (
        q_slack_words
        + MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES // 4
        + bh * ((tiles * MHA_V4_MXFP6_V_TILE_TOKENS - sequence) * 4 + 1)
    )
    fill_blocks = min(
        _MXFP6_CHAIN_MAX_FILL_BLOCKS, -(-fill_items // _QUANT_CHAIN_THREADS)
    )
    stats_blocks = (
        bh * _k_smooth_mean_chunks(sequence, sample_rows, 128)
        + fill_blocks
        + bh * tiles * 4 * 128 // _QUANT_CHAIN_THREADS
    )
    kq_blocks = bh * -(-sequence // _QUANT_CHAIN_ROTATE_ROWS) + -(
        -bh * sequence // _QUANT_CHAIN_ROTATE_ROWS
    )
    return (
        heads <= _MXFP6_CHAIN_MAX_HEADS
        and max(stats_blocks, kq_blocks) * _QUANT_CHAIN_THREADS < 2**32
    )


def mxfp6_quant_chain_applies(
    q: Tensor, k: Tensor, v: Tensor, sample_rows: int
) -> bool:
    """Whether quantize_mxfp6_qkv takes these operands: contiguous BSHD hd128 Q, K and V of one
    shape, 16-bit dtype and GPU, on gfx950, at a size its launcher takes."""
    return _quant_chain_operands_fit(q, k, v, sample_rows) and _mxfp6_quant_chain_fits(
        q.shape[0], q.shape[1], q.shape[2], sample_rows
    )


@torch.library.custom_op("aiter::mha_v4_quantize_mxfp6_qkv", mutates_args=())
def quantize_mxfp6_qkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """MXFP6 hd128 operands for MHA v4 in two launches: what k_smooth_mean(k),
    quantize_mxfp6_q(q), quantize_mxfp6_k(k, mean) and quantize_v_mxfp6_fp6_p(v) return in six
    or seven.

    Returns (q, q_scale, k_raw, k_scale_raw, v, v_scale, k_mean) in those calls' forms. For
    finite inputs every byte they write is bit for bit theirs, the zeroed slack of the Q and V
    scales included; like them, it leaves each K record's 4096 reserved bytes and the trailing
    slack of k_raw and k_scale_raw unwritten. Raises ValueError for what
    mxfp6_quant_chain_applies refuses.
    """
    if not mxfp6_quant_chain_applies(q, k, v, sample_rows):
        raise ValueError(
            "quantize_mxfp6_qkv takes contiguous hd128 BSHD bf16 or fp16 Q, K and V of one "
            "shape on one gfx950 GPU, at most 2^20 heads, at a size whose launches fit the grid"
        )
    batch, sequence, heads, head_dim = q.shape
    blocks = head_dim // 32
    tiles = mxfp6_v_tiles(sequence)
    q_out = q.new_empty((batch, sequence, heads, blocks * 24), dtype=torch.uint8)
    q_storage, q_elements = _block_scale_buffer(
        q, batch, sequence, heads, blocks, MHA_V4_QUERY_TILE_ROWS
    )
    k_size, k_scale_size = fp6_k_raw_buffer_sizes(batch, sequence, heads)
    k_raw = k.new_empty((k_size,), dtype=torch.uint8)
    k_scale_raw = k.new_empty((k_scale_size,), dtype=torch.uint8)
    v_raw = v.new_empty(
        (mxfp6_v_raw_buffer_size(batch, sequence, heads),), dtype=torch.uint8
    )
    v_storage, v_elements = _mxfp6_fp6_p_v_scale_buffer(v, batch, heads, tiles)
    k_mean = k.new_empty((batch, heads, head_dim), dtype=torch.float32)
    # The develop bridge passes the current device's stream; make that the operands' device.
    with torch.cuda.device(q.device):
        _mxfp6_quant_chain_hip(
            q_out,
            q_storage,
            k_raw,
            k_scale_raw,
            v_raw,
            v_storage,
            k_mean,
            _k_smooth_mean_partial(k, sample_rows),
            q,
            k,
            v,
            multiplier,
            sample_rows,
            min_common,
        )
    q_scale = q_storage[:q_elements].view(batch, sequence, heads, blocks)
    v_scale = v_storage[:v_elements].view(
        batch, heads, tiles * MHA_V4_MXFP6_V_SCALE_TILE_BYTES
    )
    return (
        q_out,
        q_scale,
        k_raw,
        k_scale_raw,
        _mxfp6_v_view(v_raw, batch, sequence, heads, head_dim),
        v_scale,
        k_mean,
    )


@quantize_mxfp6_qkv.register_fake
def _quantize_mxfp6_qkv_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    multiplier: float,
    sample_rows: int,
    min_common: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    del multiplier, sample_rows, min_common
    return (
        *_quantize_mxfp6_q_fake(q, 1.0),
        *_quantize_mxfp6_k_raw_fake(k),
        *_quantize_v_mxfp6_fp6_p_fake(v),
        _k_smooth_mean_fake(k, 1, 0.0),
    )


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
