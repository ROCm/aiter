# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MHA v4 recipe selection, validation, and launch APIs.

Raw BF16 BSHD operands are delegated to producers in :mod:`mha_v4_quant`.
Format and scale-mode IDs are part of the launcher ABI. Optional block-sparse
execution uses a boolean tile mask on the raw API and a ragged LUT triple on
the packed API; the work table is built inside the sparse custom op.

The quantized kernels implement Fused-Softmax Attention (arXiv 2611.09225,
https://arxiv.org/abs/2611.09225); see ``mha_v4.md``.
"""

import csv
import functools
import inspect
import math
import os
from collections.abc import Callable
from enum import IntEnum
from typing import NamedTuple, Optional, Union

import torch
from torch import Tensor

from aiter.jit.core import AITER_ROOT_DIR, compile_ops
from aiter.jit.utils.chip_info import get_gfx
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.mha_v4_quant import (
    MHA_V4_HD256,
    MHA_V4_LOG2E,
    MHA_V4_MXFP8_HD256_K_ROW_BYTES,
    MHA_V4_MXFP8_HD256_K_TILE_BYTES,
    k_smooth_mean,
    mha_v4_q_multiplier,
    mxfp4_k_view,
    mxfp4_v_view,
    mxfp6_k_view,
    mxfp6_k_view_hd256,
    mxfp8_hd256_k_tiles,
    mxfp8_k_view_hd256,
    quantize_fp8,
    quantize_fp8_rotated,
    quantize_fp8_under_scale,
    quantize_int8,
    quantize_int8_under_scale,
    quantize_mxfp4_k,
    quantize_mxfp4_k_hd256,
    quantize_mxfp4_q,
    quantize_mxfp4_q_hd256,
    quantize_mxfp6_k,
    quantize_mxfp6_k_hd256,
    quantize_mxfp6_q,
    quantize_mxfp6_q_hd256,
    quantize_mxfp8_k,
    quantize_mxfp8_k_hd256,
    quantize_mxfp8_q,
    quantize_mxfp8_q_hd256,
    quantize_v_fp8,
    quantize_v_fp8_e8m0,
    quantize_v_mxfp4_fp6_p,
    quantize_v_mxfp4_fp6_p_fp8_e8m0,
    quantize_v_mxfp4_fp6_p_hd256,
    quantize_v_mxfp6,
    quantize_v_mxfp6_fp6_p,
    quantize_v_mxfp6_fp6_p_fp8_e8m0,
    quantize_v_mxfp6_fp6_p_hd256,
    rotate_activation_hd128,
    rotate_activation_mxfp6_quant,
)
from aiter.ops.triton.attention.sol3_route import sol3_prepare
from aiter.ops.triton.attention.utils import (
    _sol_attn_pack_k,
    _sol_attn_pad_to_tile,
    block_attn_mask_to_ragged_lut,
    lse_merge,
    sol_prepare,
)
from aiter.ops.triton.utils._triton import arch_info

__all__ = (
    "MHA_V4_BLOCK_SPARSE_MODES",
    "MHA_V4_LOG2E",
    "MHA_V4_SOL3_MODE",
    "MHA_V4_SOL_MODE",
    "MHA_V4_SPARSE_MODE",
    "AttentionFormat",
    "AttentionPack",
    "AttentionScaleMode",
    "mha_v4",
    "mha_v4_block_tile",
    "mha_v4_block_tiles",
    "mha_v4_block_tiles_in_any_precision",
    "mha_v4_kv_splits",
    "mha_v4_kv_tile",
    "mha_v4_kv_tile_for_q_tile",
    "mha_v4_mx_producers",
    "mha_v4_operands",
    "mha_v4_packed",
    "mha_v4_q_multiplier",
    "mha_v4_ragged_kv",
    "mha_v4_sol",
    "mha_v4_sol3",
    "mha_v4_sparse_work_table",
    "mxfp4_k_view",
    "mxfp4_v_view",
    "mxfp6_k_view",
    "mxfp6_k_view_hd256",
    "mxfp8_k_view_hd256",
    "native_fp8_format",
    "quantize_fp8",
    "quantize_fp8_rotated",
    "quantize_fp8_under_scale",
    "quantize_int8",
    "quantize_int8_under_scale",
    "quantize_mxfp4_k",
    "quantize_mxfp4_k_hd256",
    "quantize_mxfp4_q",
    "quantize_mxfp4_q_hd256",
    "quantize_mxfp6_k",
    "quantize_mxfp6_k_hd256",
    "quantize_mxfp6_q",
    "quantize_mxfp6_q_hd256",
    "quantize_mxfp8_k",
    "quantize_mxfp8_k_hd256",
    "quantize_mxfp8_q",
    "quantize_mxfp8_q_hd256",
    "quantize_v_fp8",
    "quantize_v_mxfp4_fp6_p",
    "quantize_v_mxfp4_fp6_p_hd256",
    "quantize_v_mxfp6",
    "quantize_v_mxfp6_fp6_p",
    "quantize_v_mxfp6_fp6_p_hd256",
    "rotate_activation_hd128",
    "rotate_activation_mxfp6_quant",
    "scale_modes_for_formats",
)


def _launch_op(name: str):
    """Register a kernel launcher as a custom op writing `out` and, if it takes one, `lse`, for
    torch.compile.

    Eager calls skip the op and run the body directly. A mutating custom op's Python dispatch
    costs ~55 us per call, nearly all of it torch rebuilding the schema's argument list per
    argument; that is most of the host time of a launch, and on a short sequence more than the
    kernel itself.
    """

    def decorator(fn):
        parameters = inspect.signature(fn).parameters
        mutates = tuple(arg for arg in ("out", "lse") if arg in parameters)
        op = torch.library.custom_op(name, mutates_args=mutates)(fn)

        @functools.wraps(fn)
        def launch(*args, **kwargs):
            if torch.compiler.is_compiling():
                return op(*args, **kwargs)
            return fn(*args, **kwargs)

        launch.register_fake = op.register_fake
        return launch

    return decorator


def _mha_v4_sparse_work_table_fake(
    lut_count: Tensor,
    batch: int,
    nhead: int,
    q_tiles: int,
    q_tile: int = 256,
    kv_tiles: int = 0,
) -> Tensor:
    return lut_count.new_empty(batch * nhead * q_tiles, dtype=torch.int32)


@compile_ops("module_fmha_v4_fwd", gen_fake=_mha_v4_sparse_work_table_fake)
def mha_v4_sparse_work_table(
    lut_count: Tensor,
    batch: int,
    nhead: int,
    q_tiles: int,
    q_tile: int = 256,
    kv_tiles: int = 0,
) -> Tensor:
    """Return the tile visit order the sparse kernel would use for these LUT lengths.

    Exposed for testing. The sparse launcher builds this itself, and a wrong order only unbalances
    the waves rather than changing the result, so no test of the attention output can see it.

    Each entry packs one tile as ``q_tile | head << 16 | batch << 24``. ``q_tile`` is the row's
    query tile, which picks the order as the launcher does: above 64 rows, LUT length descending
    with ties left in raster order; at 64 rows or fewer, heads in raster order with each head's
    tiles longest first, after every tile whose LUT holds at least 90% of ``kv_tiles``, these
    themselves in raster order. ``AITER_MHA_V4_WORK_ORDER`` (``lpt``, ``head``,
    ``head-promoted`` or ``raster``) overrides that choice.
    """


class AttentionFormat(IntEnum):
    """Stable operand-encoding IDs used by the Python/C++ dispatch ABI.

    MX names are aliases for their underlying element encoding; scale
    granularity is represented independently by :class:`AttentionScaleMode`.
    """

    FP32 = 0
    FP16 = 1
    BF16 = 2
    FP8_E4M3 = 3
    FP8_E4M3_FNUZ = 4
    FP8_E5M2 = 5
    FP8_E5M2_FNUZ = 6
    FP6_E2M3 = 7
    FP6_E3M2 = 8
    FP4_E2M1 = 9
    INT8 = 10
    UINT8 = 11
    INT4 = 12
    UINT4 = 13
    # Aliases
    FP8 = FP8_E4M3
    MXFP6_E2M3 = FP6_E2M3
    MXFP6 = FP6_E2M3
    MXFP6_E3M2 = FP6_E3M2
    MXBF6 = FP6_E3M2
    MXFP4 = FP4_E2M1


class AttentionPack(IntEnum):
    """Stable IDs for V's layout within its format, the manifest's v_pack column.

    A format and scale mode do not pin a V layout: an MXFP4 V can be packed column-major for an
    FP8 P operand or in the token order an FP6 P operand contracts over, and the kernels taking
    the two are different rows.
    """

    DEFAULT = 0
    V_FOR_FP6_P = 1


class AttentionScaleMode(IntEnum):
    """Stable IDs describing how each operand's descale tensor is indexed."""

    NONE = 0
    F32_PER_TENSOR = 1
    F32_PER_HEAD = 2
    F32_PER_TOKEN = 3
    F32_PER_CHANNEL = 4
    E8M0_PER_1X32 = 5


class _RawRecipeKind(IntEnum):
    BF16 = 0
    BF16_FP8 = 1
    INT8_FP8 = 2
    MXFP8 = 3
    FP8 = 4
    MXFP6 = 5
    MXFP4 = 6


class _RawRecipePlan(NamedTuple):
    kind: _RawRecipeKind
    scale_modes: tuple[AttentionScaleMode, AttentionScaleMode, AttentionScaleMode]
    v_pack: AttentionPack


_FP8_FORMATS = (AttentionFormat.FP8_E4M3, AttentionFormat.FP8_E4M3_FNUZ)
_MX_FORMATS = (AttentionFormat.FP6_E2M3, AttentionFormat.FP4_E2M1)
_MXFP8_SCALE_MODES = (
    AttentionScaleMode.E8M0_PER_1X32,
    AttentionScaleMode.E8M0_PER_1X32,
    AttentionScaleMode.F32_PER_TENSOR,
)
_PACKED_QK_WIDTH = {
    AttentionFormat.BF16: 128,
    AttentionFormat.INT8: 128,
    AttentionFormat.FP8_E4M3: 128,
    AttentionFormat.FP8_E4M3_FNUZ: 128,
    AttentionFormat.FP6_E2M3: 96,
    AttentionFormat.FP4_E2M1: 64,
}
_MHA_V4_BASE_HEAD_DIM = 128


def _packed_qk_width(q_format: AttentionFormat, head_dim: int) -> int:
    """Packed last-dim size of a Q/K tensor. The table above is the hd128 row; every format's
    width is linear in the head dim, so scaling it is exact rather than a second table.
    """
    return _PACKED_QK_WIDTH[q_format] * head_dim // _MHA_V4_BASE_HEAD_DIM


# (Q/K format, V format) pairs with a head-dim 256 object. All are dense-only, and FP8 Q/K only
# under E8M0 block scales (MXFP8): there is no per-tensor FP8 hd256 row.
_HD256_QV = frozenset(
    {
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6),
        (AttentionFormat.FP8_E4M3, AttentionFormat.FP8_E4M3),
    }
)


def _check_head_dim(
    head_dim: int,
    q_format: AttentionFormat,
    v_format: AttentionFormat,
    sparse: bool,
    operation: str,
    mx_qk_scales: bool,
) -> None:
    if head_dim == _MHA_V4_BASE_HEAD_DIM:
        return
    if head_dim != MHA_V4_HD256:
        raise ValueError(
            f"{operation} supports head dimension 128 or 256, got {head_dim}"
        )
    if (q_format, v_format) not in _HD256_QV or (
        _is_fp8_format(q_format) and not mx_qk_scales
    ):
        raise ValueError(
            f"{operation} head dimension 256 is all-BF16, all-MXFP4, all-MXFP6 or MXFP8 only, got "
            f"{q_format.name} Q/K with {v_format.name} V"
            + (" under per-tensor scales" if _is_fp8_format(q_format) else "")
        )
    if sparse:
        raise ValueError(f"{operation} head dimension 256 is dense-only")


# hd256 runs the hd128 HIP producers on a [b, s, 2h, 128] view through separate custom ops; the
# Hadamard is then block-diagonal over the two halves, still orthogonal, so Q.K^T holds.
_MX_PRODUCERS = {
    (AttentionFormat.MXFP4, 128): (
        quantize_mxfp4_q,
        quantize_mxfp4_k,
        quantize_v_mxfp4_fp6_p,
    ),
    (AttentionFormat.MXFP4, 256): (
        quantize_mxfp4_q_hd256,
        quantize_mxfp4_k_hd256,
        quantize_v_mxfp4_fp6_p_hd256,
    ),
    (AttentionFormat.MXFP6, 128): (
        quantize_mxfp6_q,
        quantize_mxfp6_k,
        quantize_v_mxfp6_fp6_p,
    ),
    (AttentionFormat.MXFP6, 256): (
        quantize_mxfp6_q_hd256,
        quantize_mxfp6_k_hd256,
        quantize_v_mxfp6_fp6_p_hd256,
    ),
}
_MXFP6_K_VIEWS = {128: mxfp6_k_view, 256: mxfp6_k_view_hd256}


def mha_v4_mx_producers(
    qk_format: AttentionFormat, head_dim: int
) -> tuple[Callable, Callable, Callable]:
    """(Q, K, same-format FP6-P V) production quantizers for an MX Q/K format and head dim."""
    return _MX_PRODUCERS[(qk_format, head_dim)]


_MHA_V4_Q_TILE = 256
# mode=1 selects the sorted-sparse manifest rows; the launcher dispatches the same rows through
# find_config(..., mode=1).
_MHA_V4_DENSE_MODE = 0
MHA_V4_SPARSE_MODE = 1
# mode=2 selects the Sol-Attn rows, which run the same block-sparse exact pass and then correct it
# with a pooled approximate pass, so they share the sparse modes' block geometry.
MHA_V4_SOL_MODE = 2
MHA_V4_BLOCK_SPARSE_MODES = (MHA_V4_SPARSE_MODE, MHA_V4_SOL_MODE)
# mode=4 selects the Sol^3 rows: Sol-Attn plus a pass over individually selected keys. They exist
# for few recipes, so a geometry query only takes them into account when it names this mode.
MHA_V4_SOL3_MODE = 4
_MHA_V4_TILED_MODES = (*MHA_V4_BLOCK_SPARSE_MODES, MHA_V4_SOL3_MODE)

# Shared-K component, relative to a typical K row, above which removing it improves quantization.
# Real video models run to 0.67 (HunyuanVideo 1.5) and 0.76 (Wan) at the extreme, and on the one
# captured layer above 0.7 the recipes disagree: FP8 lost 7% while MXFP4 and F8F6 gained. The win
# is only consistent past ~0.85, where it is already 1.16x-1.31x, so the gate sits there and
# leaves every layer either model actually produces untouched.
_K_SMOOTH_MIN_COMMON = 0.85
_K_SMOOTH_SAMPLE_ROWS = 2048

# Fewest keys kv_splits="auto" gives a split. A dense work-group spends ~8 us before its first key
# and ~0.02 us per key at full occupancy, so a much shorter range is mostly overhead.
_MHA_V4_MIN_KV_SPLIT_TOKENS = 512
# The cost model kv_splits="auto" uses past half a wave, fit on MI355X BF16 (graph replay, 22
# DiT shapes); its picks are within 1.1% of the best measured count on 50. A round with only
# some CUs busy costs this floor of a full one plus its fill times the rest.
_MHA_V4_PARTIAL_ROUND_FLOOR = 0.40
# The merge per split and output row of one head, in keys of a work-group's KV loop.
_MHA_V4_MERGE_KEYS_PER_ROW = 0.00645
# INT8 and FP8 Q/K rows walk a key faster than BF16's, so the same merge is worth more of their
# keys. Only those were measured; other formats keep BF16's merge.
_MHA_V4_MERGE_SCALE_8BIT_QK = 1.5
_MHA_V4_MERGE_8BIT_QK_FORMATS = (AttentionFormat.INT8, *_FP8_FORMATS)
# Past batch 1 the queries are copied once per split, about a merge's traffic again.
_MHA_V4_MERGE_SCALE_BATCHED = 2.0
# The merge unrolls over the count, and no measured shape gained past 6.
_MHA_V4_MAX_AUTO_KV_SPLITS = 16
# kv_splits="auto" under a causal mask, whose slices are cut inside the kernel: the fewest keys
# of the longest walk a slice keeps, the most slices (no measured shape gained past 8), and a cost
# model in keys of that walk, fit on MI355X and MI350X (graph replay, hd256 MXFP4/6/8, 14 shapes
# of 20 to 256 work-groups). Its picks are 1.8% above the best measured count on average, 14% at
# most, and never above the unsplit launch; on 9 further shapes of 8 to 288 work-groups, 2.9%
# and 11%. A loaded GPU walks a key slower, so the work shared by the CUs counts this many times;
# a round of work-groups past the first costs these keys before it walks any; and the merge
# costs a launch plus every output row of every slice.
_MHA_V4_MIN_CAUSAL_SLICE_TOKENS = 256
_MHA_V4_MAX_CAUSAL_KV_SPLITS = 8
_MHA_V4_CAUSAL_LOAD = 1.5
_MHA_V4_CAUSAL_ROUND_KEYS = 500
_MHA_V4_CAUSAL_MERGE_KEYS = 375
_MHA_V4_CAUSAL_MERGE_KEYS_PER_ROW = 0.015
# The MXFP8 row (FP8 Q) walks a key 1.5 times slower than the MXFP4 row, so its rounds and merge
# are worth that many fewer of its keys: at 128 to 256 work-groups two slices take 6-14% less
# time than one for MXFP8 and none for MXFP4.
_MHA_V4_CAUSAL_FP8_KEY_TIME = 1.5


def native_fp8_format() -> AttentionFormat:
    """Return the FP8 E4M3 encoding native to the active GPU architecture."""
    return (
        AttentionFormat.FP8_E4M3_FNUZ
        if get_gfx() == "gfx942"
        else AttentionFormat.FP8_E4M3
    )


@functools.cache
def mha_v4_kv_tile(operands=None, mode=None) -> int:
    """Return the KV tile of the DEFAULT block-sparse MHA v4 geometry on the active GPU.

    Read from the same manifest the launcher dispatches on rather than restated here, so adding a
    sparse row with a different tile cannot leave the two disagreeing. Narrowed by `operands` and
    `mode` as mha_v4_kv_tile_for_q_tile is, which see, and which explains why naming a recipe is
    not optional on an arch whose rows differ at this Q tile.
    """
    return mha_v4_block_tile(operands, mode)[1]


@functools.cache
def mha_v4_block_tile(operands=None, mode=None) -> tuple[int, int]:
    """Return the default block-sparse (q_tile, kv_tile) for a recipe on the active GPU.

    The default is that recipe's geometry at _MHA_V4_Q_TILE. An arch may ship a finer one -- gfx950
    also has a 64x64 row for every recipe, for models routed more finely than their Q tile -- and
    mha_v4_block_tiles() lists every geometry a recipe has.

    `operands` is not optional in practice on gfx950, because its rows no longer agree on the KV
    tile at this Q tile: BF16 and BF16/FP8 route on 64 tokens and everything else on 128. Asking
    without them raises rather than picking one, since the caller is about to shape a mask to the
    answer and a mask cut for the wrong block is not a near miss.
    """
    return (_MHA_V4_Q_TILE, mha_v4_kv_tile_for_q_tile(_MHA_V4_Q_TILE, operands, mode))


@functools.cache
def mha_v4_kv_tile_for_q_tile(q_tile: int, operands=None, mode=None) -> int:
    """Return the KV tile the block-sparse rows serve at `q_tile`, or 0 if none does.

    A Q tile pins the KV tile because the two are one kernel: the geometry is a property of the
    manifest row, not a pair a caller may mix. Returning 0 rather than raising lets a caller offer
    a geometry and fall back, which is the shape the validation in mha_v4_packed() wants.

    Both filters are optional and both narrow what is being asked:

    operands is what mha_v4_operands() builds -- the three formats, their three scale modes and V's
    packing, which together are what picks a manifest row. It matters because an arch need not
    serve every geometry in every precision: gfx950 has 256x128 rows for FP8 but not for BF16, so
    asking without operands says 256x128 exists and asking with BF16 ones says it does not. The
    scale modes are part of it and not an over-specification, since the FP8 and MXFP8 rows take
    the same three formats and differ only there.

    mode picks one of MHA_V4_BLOCK_SPARSE_MODES instead of answering for all of them. Left None
    the modes are intersected rather than unioned, since a caller shaping a mask has not yet chosen
    how to route it and a geometry is only safe when either mode can serve it. That intersection is
    only meaningful across whole modes, though: the modes need not agree on operands at a given
    geometry (MXFP6 Q/K with an FP8 V has a 256x128 sorted-sparse row and no Sol-Attn one), so a
    caller narrowing by operands has committed to one mode and should name it.
    """
    return _mha_v4_kv_tile_for_q_tile_from_manifest(
        q_tile,
        *(_ANY_OPERANDS if operands is None else operands),
        _ANY_MODE if mode is None else int(mode),
    )


def mha_v4_block_tiles(operands=None, mode=None) -> tuple[tuple[int, int], ...]:
    """Every block-sparse (q_tile, kv_tile) the active GPU has kernels for, ascending.

    Narrowed by `operands` and `mode` as mha_v4_kv_tile_for_q_tile is, which see.

    Unlike the accessors above this reads the manifest unguarded, so it is NOT traceable -- it is
    for choosing a geometry and for error messages, both of which happen outside a compiled region.
    """
    return tuple(
        (q_tile, kv_tile)
        for q_tile, kv_tile in (
            (q_tile, mha_v4_kv_tile_for_q_tile(q_tile, operands, mode))
            for q_tile in _mha_v4_block_q_tiles_from_manifest()
        )
        if kv_tile
    )


def mha_v4_operands(
    q_format,
    k_format,
    v_format,
    q_scale_mode,
    k_scale_mode,
    v_scale_mode,
    v_pack=AttentionPack.DEFAULT,
) -> tuple[int, ...]:
    """The seven values that pick a manifest row, as ints, for the geometry queries above.

    The six formats and scale modes, then V's AttentionPack. Plain ints rather than the enums so
    the value is hashable for their caches and carryable through the torch.compile guard the
    manifest read sits behind.
    """
    return (
        int(q_format),
        int(k_format),
        int(v_format),
        int(q_scale_mode),
        int(k_scale_mode),
        int(v_scale_mode),
        int(v_pack),
    )


# Wildcards for the queries above, negative because every real format, scale mode, pack and mode
# is not: 0 is a valid value for all of them, so it cannot stand for "unspecified".
_ANY_OPERANDS = (-1,) * 7
_ANY_MODE = -1


# The reads have to sit behind the guard, not just behind the caches above: Dynamo traces the body
# of a cached function regardless of whether the cache is warm, and `open` is not traceable, so an
# unguarded read costs two graph breaks on every mha_v4(block_mask=...) trace and fails outright
# under fullgraph=True. get_gfx() keeps its own rocminfo probe opaque the same way. The guard only
# carries scalars, which is why this is a query per Q tile rather than one call returning the set.
@torch_compile_guard()
def _mha_v4_kv_tile_for_q_tile_from_manifest(
    q_tile: int,
    q_format: int,
    k_format: int,
    v_format: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    v_pack: int,
    mode: int,
) -> int:
    wanted = (
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack,
    )

    def serves(row):
        return row[_ROW_TS_QO] == q_tile and all(
            want < 0 or want == have for want, have in zip(wanted, row)
        )

    by_mode = _mha_v4_block_rows_from_manifest()
    if mode != _ANY_MODE:
        if mode not in by_mode:
            raise ValueError(
                f"mode={mode} is not block-sparse; MHA v4 geometry is a property of the "
                f"{_MHA_V4_TILED_MODES} rows"
            )
        by_mode = {mode: by_mode[mode]}
    else:
        by_mode = {mode: by_mode[mode] for mode in MHA_V4_BLOCK_SPARSE_MODES}
    # Intersected rather than unioned: a caller that named no mode builds one mask and may route it
    # either way, so a geometry is only usable when every mode can serve it. A mode this arch ships
    # no rows for cannot be routed to at all, so it does not constrain the mask.
    shipped = [rows for rows in by_mode.values() if rows] or [frozenset()]
    kv_tiles = set.intersection(
        *({row[_ROW_TS_KV] for row in rows if serves(row)} for rows in shipped)
    )
    if len(kv_tiles) > 1:
        raise ValueError(
            f"{get_gfx()} block-sparse rows disagree on ts_kv at ts_qo={q_tile} "
            f"({sorted(kv_tiles)}); the mask geometry a caller builds is only well defined when "
            "they agree"
        )
    return kv_tiles.pop() if kv_tiles else 0


def mha_v4_block_tiles_in_any_precision(mode: int) -> tuple[tuple[int, int], ...]:
    """Every (q_tile, kv_tile) this GPU has a `mode` row for, without collapsing precisions.

    mha_v4_block_tiles() answers one KV tile per Q tile, which is what a caller shaping a mask
    needs and is why it refuses where the rows disagree. This is for describing the hardware --
    error messages and "is this tile buildable at all" checks -- which want the whole set and must
    not raise on their way to reporting something else. It is no use for choosing a geometry: a
    tile listed here may exist in a precision the caller is not running.
    """
    rows = _mha_v4_block_rows_from_manifest()[mode]
    return tuple(sorted({(row[_ROW_TS_QO], row[_ROW_TS_KV]) for row in rows}))


@functools.cache
def mha_v4_ragged_kv(operands, mode, block_tile=None) -> bool:
    """Whether the `mode` row for `operands` takes a key length that is not a multiple of its tile.

    A ragged row masks the keys past the end of a short last block itself, so a caller hands it
    the true key length; anything else needs K/V padded to a whole number of blocks, which
    mha_v4_packed() checks and refuses. This is the answer a caller wants before deciding to pad,
    since padding with zero keys is not free -- each one draws softmax weight exp(-max) rather
    than none -- and the ragged rows make it unnecessary.

    operands is what mha_v4_operands() builds and mode one of MHA_V4_BLOCK_SPARSE_MODES. Neither
    is optional, because the capability belongs to one row: every gfx942 and gfx950 block-sparse
    and Sol-Attn row is ragged today, but a row may not be. block_tile defaults to the geometry these
    operands dispatch at, as mha_v4_block_tile() answers it.
    """
    q_tile, kv_tile = (
        mha_v4_block_tile(operands, mode) if block_tile is None else tuple(block_tile)
    )
    return bool(_mha_v4_ragged_kv_from_manifest(q_tile, kv_tile, *operands, int(mode)))


def _mha_v4_block_q_tiles_from_manifest() -> tuple[int, ...]:
    by_mode = _mha_v4_block_rows_from_manifest()
    return tuple(sorted({row[_ROW_TS_QO] for rows in by_mode.values() for row in rows}))


# A row as _mha_v4_block_rows_from_manifest stores it: mha_v4_operands()'s seven values, then the
# geometry, then the ragged_kv capability. One order for both, so a filter can zip a query against
# a row's head.
_ROW_TS_QO, _ROW_TS_KV, _ROW_RAGGED_KV = 7, 8, 9


@torch_compile_guard()
def _mha_v4_ragged_kv_from_manifest(
    q_tile: int,
    kv_tile: int,
    q_format: int,
    k_format: int,
    v_format: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    v_pack: int,
    mode: int,
) -> int:
    """1 if the `mode` row for these operands and geometry masks a short last KV block, else 0."""
    head = (
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack,
        q_tile,
        kv_tile,
    )
    rows = _mha_v4_block_rows_from_manifest()[mode]
    return int(any(row[_ROW_RAGGED_KV] for row in rows if row[:_ROW_RAGGED_KV] == head))


@functools.cache
def _mha_v4_block_rows_from_manifest() -> dict[int, frozenset[tuple[int, ...]]]:
    """Block-sparse manifest rows per mode, each as mha_v4_operands() + (ts_qo, ts_kv, ragged_kv).

    The operands are carried because a geometry can be precision-specific; see
    mha_v4_kv_tile_for_q_tile.
    """
    gfx = get_gfx()
    manifest = _mha_v4_manifest_path(gfx)
    by_mode: dict[int, set[tuple[int, ...]]] = {
        mode: set() for mode in _MHA_V4_TILED_MODES
    }
    try:
        with open(manifest, newline="") as handle:
            for row in csv.DictReader(
                filter(lambda line: not line.startswith("#"), handle)
            ):
                mode = int(row["mode"])
                if mode in by_mode:
                    by_mode[mode].add(
                        mha_v4_operands(
                            row["q_format"],
                            row["k_format"],
                            row["v_format"],
                            row["q_scale_mode"],
                            row["k_scale_mode"],
                            row["v_scale_mode"],
                            row.get("v_pack") or 0,
                        )
                        + (
                            int(row["ts_qo"]),
                            int(row["ts_kv"]),
                            int(row.get("ragged_kv") or 0),
                        )
                    )
    except FileNotFoundError as error:
        raise ValueError(
            f"no MHA v4 manifest for {gfx} at {manifest}; block-sparse MHA v4 is "
            "unavailable on this GPU"
        ) from error
    if not any(by_mode.values()):
        raise ValueError(
            f"{gfx} has no manifest row for any block-sparse mode "
            f"{MHA_V4_BLOCK_SPARSE_MODES}"
        )
    return {mode: frozenset(rows) for mode, rows in by_mode.items()}


def _mha_v4_manifest_path(gfx: str) -> str:
    asm_dir = os.environ.get("AITER_ASM_DIR", os.path.join(AITER_ROOT_DIR, "hsa"))
    return os.path.join(asm_dir, gfx, "fmha_v4_fwd", "fmha_v4_fwd.csv")


@functools.cache
def _mha_v4_dense_rows_from_manifest(mask: int = 0) -> frozenset[tuple[int, ...]]:
    """Dense manifest rows of one `mask`, each as mha_v4_operands() + (hdim_q, ts_kv).

    The head dimension is carried because the hd256 MX rows take the same operands as their hd128
    rows on a different KV tile.
    """
    gfx = get_gfx()
    manifest = _mha_v4_manifest_path(gfx)
    rows: set[tuple[int, ...]] = set()
    try:
        with open(manifest, newline="") as handle:
            for row in csv.DictReader(
                filter(lambda line: not line.startswith("#"), handle)
            ):
                if (
                    int(row["mode"]) == _MHA_V4_DENSE_MODE
                    and int(row.get("mask") or 0) == mask
                ):
                    rows.add(
                        mha_v4_operands(
                            row["q_format"],
                            row["k_format"],
                            row["v_format"],
                            row["q_scale_mode"],
                            row["k_scale_mode"],
                            row["v_scale_mode"],
                            row.get("v_pack") or 0,
                        )
                        + (int(row["hdim_q"]), int(row["ts_kv"]))
                    )
    except FileNotFoundError as error:
        raise ValueError(
            f"no MHA v4 manifest for {gfx} at {manifest}; MHA v4 is unavailable on this GPU"
        ) from error
    return frozenset(rows)


# Behind the guard for the reason _mha_v4_kv_tile_for_q_tile_from_manifest is: mha_v4 reads it
# while resolving kv_splits, inside a compiled region.
@torch_compile_guard()
def _mha_v4_dense_kv_tile_from_manifest(
    q_format: int,
    k_format: int,
    v_format: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    v_pack: int,
    head_dim: int,
    mask: int,
) -> int:
    head = (
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack,
        head_dim,
    )
    kv_tiles = {
        row[-1] for row in _mha_v4_dense_rows_from_manifest(mask) if row[:-1] == head
    }
    if len(kv_tiles) > 1:
        raise ValueError(
            f"{get_gfx()} has dense rows on KV tiles {sorted(kv_tiles)} for one recipe"
        )
    return kv_tiles.pop() if kv_tiles else 0


@functools.cache
def _mha_v4_dense_kv_tile(operands, head_dim: int, mask: int = 0) -> int:
    """The KV tile of the dense row for `operands` (mha_v4_operands()) at `head_dim`, or 0.

    Not mha_v4_kv_tile(), which answers for the block-sparse rows: a dense row need not share
    its recipe's sparse geometry. `mask` 1 asks for the causal row.
    """
    return _mha_v4_dense_kv_tile_from_manifest(*operands, head_dim, mask)


def _is_fp8_format(format: AttentionFormat) -> bool:
    return format in _FP8_FORMATS


def _validate_format_contract(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
) -> None:
    if q_format == AttentionFormat.FP6_E3M2:
        raise NotImplementedError(
            "FP6 E3M2 has a reserved format ID but no kernel row yet"
        )
    if q_format != k_format:
        raise ValueError("MHA v4 currently requires matching Q and K formats")
    if q_format == AttentionFormat.BF16:
        if v_format != AttentionFormat.BF16 and not _is_fp8_format(v_format):
            raise ValueError("BF16 Q/K currently requires BF16 or FP8 V")
        return
    if q_format not in _PACKED_QK_WIDTH:
        raise ValueError(f"unsupported Q/K format: {q_format!r}")
    if v_format not in (
        *_FP8_FORMATS,
        AttentionFormat.FP6_E2M3,
        AttentionFormat.FP4_E2M1,
    ):
        raise ValueError(f"unsupported V format: {v_format!r}")
    if q_format == AttentionFormat.INT8 and v_format not in _FP8_FORMATS:
        raise ValueError("INT8 Q/K currently requires FP8 V")
    if q_format in _FP8_FORMATS and v_format not in (
        q_format,
        AttentionFormat.MXFP6,
    ):
        raise ValueError("FP8 Q/K requires matching FP8 or MXFP6 V")


def _validate_pack_contract(
    v_format: AttentionFormat,
    v_pack: AttentionPack,
) -> None:
    if v_pack == AttentionPack.DEFAULT:
        return
    if v_pack == AttentionPack.V_FOR_FP6_P and v_format in (
        AttentionFormat.FP6_E2M3,
        AttentionFormat.FP4_E2M1,
    ):
        return
    raise ValueError(f"unsupported V pack {v_pack.name} for format {v_format.name}")


def scale_modes_for_formats(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
) -> tuple[AttentionScaleMode, AttentionScaleMode, AttentionScaleMode]:
    """Return the canonical Q, K, and V scale modes for a format recipe."""
    _validate_format_contract(q_format, k_format, v_format)
    if q_format == AttentionFormat.BF16:
        return (
            AttentionScaleMode.NONE,
            AttentionScaleMode.NONE,
            (
                AttentionScaleMode.NONE
                if v_format == AttentionFormat.BF16
                else AttentionScaleMode.F32_PER_TENSOR
            ),
        )
    if q_format == AttentionFormat.INT8 or q_format in _FP8_FORMATS:
        v_scale_mode = (
            AttentionScaleMode.F32_PER_TENSOR
            if _is_fp8_format(v_format)
            else AttentionScaleMode.E8M0_PER_1X32
        )
        return (
            AttentionScaleMode.F32_PER_TENSOR,
            AttentionScaleMode.F32_PER_TENSOR,
            v_scale_mode,
        )
    if q_format in _MX_FORMATS:
        v_scale_mode = (
            AttentionScaleMode.F32_PER_CHANNEL
            if _is_fp8_format(v_format)
            else AttentionScaleMode.E8M0_PER_1X32
        )
        return (
            AttentionScaleMode.E8M0_PER_1X32,
            AttentionScaleMode.E8M0_PER_1X32,
            v_scale_mode,
        )
    raise NotImplementedError(
        f"raw preprocessing is not implemented for Q/K format {q_format.name}"
    )


def _validate_scale_recipe(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    scale_modes: tuple[AttentionScaleMode, AttentionScaleMode, AttentionScaleMode],
) -> None:
    canonical_scale_modes = scale_modes_for_formats(q_format, k_format, v_format)
    is_mxfp8_recipe = (
        q_format in _FP8_FORMATS
        and k_format == q_format
        and v_format == q_format
        and scale_modes == _MXFP8_SCALE_MODES
    )
    if scale_modes != canonical_scale_modes and not is_mxfp8_recipe:
        raise ValueError(
            "unsupported scale recipe for formats: "
            f"got {tuple(mode.name for mode in scale_modes)}, "
            f"expected {tuple(mode.name for mode in canonical_scale_modes)}"
        )


def _raw_scale_recipe(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    q_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
    k_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
    v_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
) -> tuple[AttentionScaleMode, AttentionScaleMode, AttentionScaleMode]:
    provided = (
        q_scale_mode is not None,
        k_scale_mode is not None,
        v_scale_mode is not None,
    )
    if not any(provided):
        return scale_modes_for_formats(q_format, k_format, v_format)
    if not all(provided):
        raise ValueError(
            "q_scale_mode, k_scale_mode, and v_scale_mode must all be set or all omitted"
        )
    scale_modes = (q_scale_mode, k_scale_mode, v_scale_mode)
    _validate_scale_recipe(q_format, k_format, v_format, scale_modes)
    return scale_modes


def _resolve_raw_recipe(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    q_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
    k_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
    v_scale_mode: Optional[AttentionScaleMode],  # noqa: UP045
    *,
    sparse: bool,
) -> _RawRecipePlan:
    scale_modes = _raw_scale_recipe(
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
    )

    if q_format == AttentionFormat.BF16:
        kind = (
            _RawRecipeKind.BF16
            if v_format == AttentionFormat.BF16
            else _RawRecipeKind.BF16_FP8
        )
    elif scale_modes == _MXFP8_SCALE_MODES:
        kind = _RawRecipeKind.MXFP8
    elif q_format == AttentionFormat.INT8:
        kind = _RawRecipeKind.INT8_FP8
    elif q_format in _FP8_FORMATS:
        kind = _RawRecipeKind.FP8
    elif q_format == AttentionFormat.MXFP4:
        if v_format != AttentionFormat.MXFP4:
            # Retired, not pending: the MXFP4-Q/FP8-V row was dropped from the manifest, and no
            # other V has ever had one.
            raise NotImplementedError(
                "MHA v4 MXFP4 Q/K requires MXFP4 V; no other V row exists "
                f"(got Q={q_format.name}, K={k_format.name}, V={v_format.name})"
            )
        kind = _RawRecipeKind.MXFP4
    elif q_format == AttentionFormat.MXFP6:
        kind = _RawRecipeKind.MXFP6
    else:
        raise NotImplementedError(
            "raw preprocessing is not implemented yet for "
            f"Q={q_format.name}, K={k_format.name}, V={v_format.name}"
        )

    # FP6-P rows need V repacked to match the FP6 P operand's K layout, or the kernel reads V rows
    # in the wrong order. Dense and sparse agree on this per recipe; the mode never changes it.
    uses_fp6_p_pack = (
        (kind == _RawRecipeKind.FP8 and v_format == AttentionFormat.MXFP6)
        or (
            kind == _RawRecipeKind.MXFP6
            and v_format in (AttentionFormat.MXFP6, AttentionFormat.MXFP4)
        )
        or (kind == _RawRecipeKind.MXFP4 and v_format == AttentionFormat.MXFP4)
    )
    v_pack = AttentionPack.V_FOR_FP6_P if uses_fp6_p_pack else AttentionPack.DEFAULT
    return _RawRecipePlan(kind, scale_modes, v_pack)


def _packed_lut_triple(
    kv_block_indices: Optional[Tensor],  # noqa: UP045
    lut_start: Optional[Tensor],  # noqa: UP045
    lut_count: Optional[Tensor],  # noqa: UP045
) -> Optional[tuple[Tensor, Tensor, Tensor]]:  # noqa: UP045
    present = (
        kv_block_indices is not None,
        lut_start is not None,
        lut_count is not None,
    )
    if not any(present):
        return None
    if not all(present):
        raise ValueError(
            "kv_block_indices, lut_start, and lut_count must all be set or all omitted"
        )
    return kv_block_indices, lut_start, lut_count


def _block_mask_to_lut(
    block_mask: Tensor, query: Tensor, key: Tensor, block_tile: tuple[int, int]
) -> tuple[Tensor, Tensor, Tensor]:
    batch, query_length, query_heads, _ = query.shape
    key_length = key.shape[1]
    q_tile, kv_tile = block_tile
    q_tiles = (query_length + q_tile - 1) // q_tile
    kv_tiles = (key_length + kv_tile - 1) // kv_tile
    # The conversion below counts selected blocks with an arithmetic sum but fills the index list
    # from truthiness, so anything other than bool can make lut_count disagree with the entries
    # actually written.
    if block_mask.dtype != torch.bool:
        raise ValueError(f"block_mask must be a bool tensor, got {block_mask.dtype}")
    if block_mask.device != query.device:
        raise ValueError(
            f"block_mask must be on the same device as Q; got {block_mask.device} "
            f"and {query.device}"
        )
    if block_mask.dim() == 4:
        expected = (batch, query_heads, q_tiles, kv_tiles)
        if tuple(block_mask.shape) != expected:
            raise ValueError(
                "block_mask must have shape [batch, heads, "
                f"ceil(Sq/{q_tile}), ceil(Sk/{kv_tile})]; "
                f"got {tuple(block_mask.shape)}, expected {expected}"
            )
    elif block_mask.dim() == 3:
        expected = (batch, q_tiles, kv_tiles)
        if tuple(block_mask.shape) != expected:
            raise ValueError(
                "block_mask must have shape [batch, "
                f"ceil(Sq/{q_tile}), ceil(Sk/{kv_tile})] "
                f"or the 4-D per-head form; got {tuple(block_mask.shape)}, "
                f"expected {expected}"
            )
    else:
        raise ValueError(
            "block_mask must be 3-D [batch, Qtiles, KVtiles] or "
            "4-D [batch, heads, Qtiles, KVtiles]"
        )
    lut = block_attn_mask_to_ragged_lut(
        block_mask,
        num_heads=query_heads,
        return_none_if_dense=False,
    )
    if lut is None:
        raise RuntimeError("block_attn_mask_to_ragged_lut returned None")
    return lut


def _fmha_v4_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int,
    kv_splits: int,
) -> None:
    del q, k, v, q_descale, k_descale, v_descale
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del out, seqlens_k, lse, causal_block, kv_splits


@compile_ops(
    "module_fmha_v4_fwd",
    fc_name="fmha_v4_fwd",
    gen_fake=_fmha_v4_fwd_fake,
)
def _fmha_v4_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int,
    kv_splits: int,
) -> None: ...


@_launch_op("aiter::mha_v4_fwd_launch")
def _mha_v4_fwd_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    _fmha_v4_fwd(
        q,
        k,
        v,
        q if q_descale is None else q_descale,
        k if k_descale is None else k_descale,
        v if v_descale is None else v_descale,
        out,
        q_format,
        k_format,
        v_format,
        v_pack,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale,
        seqlens_k,
        lse,
        causal_block,
        kv_splits,
    )


@_mha_v4_fwd_launch.register_fake
def _mha_v4_fwd_launch_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    del q, k, v, q_descale, k_descale, v_descale, out
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del seqlens_k, lse, causal_block, kv_splits


def _fmha_v4_fwd_sparse_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, q_descale, k_descale, v_descale
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile
    del out, lse


@compile_ops(
    "module_fmha_v4_fwd",
    fc_name="fmha_v4_fwd_sparse",
    gen_fake=_fmha_v4_fwd_sparse_fake,
)
def _fmha_v4_fwd_sparse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
) -> None: ...


@_launch_op("aiter::mha_v4_fwd_sparse_launch")
def _mha_v4_fwd_sparse_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
) -> None:
    _fmha_v4_fwd_sparse(
        q,
        k,
        v,
        q if q_descale is None else q_descale,
        k if k_descale is None else k_descale,
        v if v_descale is None else v_descale,
        out,
        q_format,
        k_format,
        v_format,
        v_pack,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale,
        kv_block_indices,
        lut_start,
        lut_count,
        q_tile,
        kv_tile,
        lse,
    )


@_mha_v4_fwd_sparse_launch.register_fake
def _mha_v4_fwd_sparse_launch_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
) -> None:
    del q, k, v, q_descale, k_descale, v_descale, out, lse
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile


def _fmha_v4_fwd_thd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    softmax_scale: float,
    causal: bool,
    kv_splits: int = 1,
    lse: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, out, cu_seqlens, max_seqlen, softmax_scale, causal, kv_splits, lse


@compile_ops(
    "module_fmha_v4_fwd",
    fc_name="fmha_v4_fwd_thd",
    gen_fake=_fmha_v4_fwd_thd_fake,
)
def _fmha_v4_fwd_thd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    softmax_scale: float,
    causal: bool,
    kv_splits: int = 1,
    lse: Optional[Tensor] = None,  # noqa: UP045
) -> None: ...


@_launch_op("aiter::mha_v4_fwd_thd_launch")
def _mha_v4_fwd_thd_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    softmax_scale: float,
    causal: bool,
    kv_splits: int,
    lse: Optional[Tensor],  # noqa: UP045
) -> None:
    _fmha_v4_fwd_thd(
        q, k, v, out, cu_seqlens, max_seqlen, softmax_scale, causal, kv_splits, lse
    )


@_mha_v4_fwd_thd_launch.register_fake
def _mha_v4_fwd_thd_launch_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    softmax_scale: float,
    causal: bool,
    kv_splits: int,
    lse: Optional[Tensor],  # noqa: UP045
) -> None:
    del q, k, v, out, cu_seqlens, max_seqlen, softmax_scale, causal, kv_splits, lse


# (q_format, v_format) rows whose code object implements the LSE epilogue. The kernels branch on
# the s_lse kernarg, so an object without the epilogue would silently leave the buffer untouched
# instead of failing. Keyed on the pair because one Q format spans several rows (FP8 Q reaches both
# the fp8 and the f8f6 object).
_LSE_CAPABLE_QV = frozenset(
    {
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.FP8_E4M3, AttentionFormat.FP8_E4M3),
        (AttentionFormat.FP8_E4M3_FNUZ, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.FP8_E4M3, AttentionFormat.MXFP6),
        (AttentionFormat.FP8_E4M3_FNUZ, AttentionFormat.MXFP6),
        (AttentionFormat.INT8, AttentionFormat.FP8_E4M3),
        (AttentionFormat.INT8, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6, AttentionFormat.FP8_E4M3),
        (AttentionFormat.MXFP6, AttentionFormat.FP8_E4M3_FNUZ),
    }
)


def _fmha_v4_fwd_sol_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_bitmap: Tensor,
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
    kv_range_tokens: int = 0,
    mean_k_var: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_k_var_scale: Optional[Tensor] = None,  # noqa: UP045
    tilt_rank: int = 0,
    tilt_plane_stride: int = 0,
    tilt_shift: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, q_descale, k_descale, v_descale
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile
    del mean_k, mean_v, block_bitmap, mean_k_scale, mean_v_scale
    del out, lse, kv_range_tokens, mean_k_var, sorted_dispatch, mean_k_var_scale
    del tilt_rank, tilt_plane_stride, tilt_shift


@compile_ops(
    "module_fmha_v4_fwd",
    fc_name="fmha_v4_fwd_sol",
    gen_fake=_fmha_v4_fwd_sol_fake,
)
def _fmha_v4_fwd_sol(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_bitmap: Tensor,
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
    kv_range_tokens: int = 0,
    mean_k_var: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_k_var_scale: Optional[Tensor] = None,  # noqa: UP045
    tilt_rank: int = 0,
    tilt_plane_stride: int = 0,
    tilt_shift: Optional[Tensor] = None,  # noqa: UP045
) -> None: ...


@torch.library.custom_op("aiter::mha_v4_fwd_sol_launch", mutates_args=("out", "lse"))
def _mha_v4_fwd_sol_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_bitmap: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    kv_range_tokens: int = 0,
    mean_k_var: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_k_var_scale: Optional[Tensor] = None,  # noqa: UP045
    tilt_rank: int = 0,
    tilt_plane_stride: int = 0,
    tilt_shift: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    _fmha_v4_fwd_sol(
        q,
        k,
        v,
        q if q_descale is None else q_descale,
        k if k_descale is None else k_descale,
        v if v_descale is None else v_descale,
        out,
        q_format,
        k_format,
        v_format,
        v_pack,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale,
        kv_block_indices,
        lut_start,
        lut_count,
        mean_k,
        mean_v,
        block_bitmap,
        mean_k_scale,
        mean_v_scale,
        q_tile,
        kv_tile,
        lse,
        kv_range_tokens,
        mean_k_var,
        sorted_dispatch,
        mean_k_var_scale,
        tilt_rank,
        tilt_plane_stride,
        tilt_shift,
    )


@_mha_v4_fwd_sol_launch.register_fake
def _mha_v4_fwd_sol_launch_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_bitmap: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    kv_range_tokens: int = 0,
    mean_k_var: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_k_var_scale: Optional[Tensor] = None,  # noqa: UP045
    tilt_rank: int = 0,
    tilt_plane_stride: int = 0,
    tilt_shift: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, q_descale, k_descale, v_descale, out, lse
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile
    del (
        mean_k,
        mean_v,
        block_bitmap,
        mean_k_scale,
        mean_v_scale,
        kv_range_tokens,
        mean_k_var,
    )
    del sorted_dispatch, mean_k_var_scale


def _sol_attn_triple(
    mean_k: Optional[Tensor],  # noqa: UP045
    mean_v: Optional[Tensor],  # noqa: UP045
    block_bitmap: Optional[Tensor],  # noqa: UP045
) -> Optional[tuple[Tensor, Tensor, Tensor]]:  # noqa: UP045
    present = (
        mean_k is not None,
        mean_v is not None,
        block_bitmap is not None,
    )
    if not any(present):
        return None
    if not all(present):
        raise ValueError(
            "mean_k, mean_v, and block_bitmap must all be set or all omitted"
        )
    return mean_k, mean_v, block_bitmap


def _fmha_v4_fwd_sol3_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_remaining: Tensor,
    token_ids: Tensor,
    token_start: Tensor,
    token_count: Tensor,
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    v_tok: Optional[Tensor] = None,  # noqa: UP045
    v_tok_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, q_descale, k_descale, v_descale, out, lse
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile
    del mean_k, mean_v, block_remaining, token_ids, token_start, token_count
    del sorted_dispatch, mean_v_scale, v_tok, v_tok_scale, mean_k_scale


@compile_ops(
    "module_fmha_v4_fwd",
    fc_name="fmha_v4_fwd_sol3",
    gen_fake=_fmha_v4_fwd_sol3_fake,
)
def _fmha_v4_fwd_sol3(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_remaining: Tensor,
    token_ids: Tensor,
    token_start: Tensor,
    token_count: Tensor,
    q_tile: int = 0,
    kv_tile: int = 0,
    lse: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: int = -1,
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    v_tok: Optional[Tensor] = None,  # noqa: UP045
    v_tok_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
) -> None: ...


@_launch_op("aiter::mha_v4_fwd_sol3_launch")
def _mha_v4_fwd_sol3_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_remaining: Tensor,
    token_ids: Tensor,
    token_start: Tensor,
    token_count: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    sorted_dispatch: int = -1,
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    v_tok: Optional[Tensor] = None,  # noqa: UP045
    v_tok_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    _fmha_v4_fwd_sol3(
        q,
        k,
        v,
        q if q_descale is None else q_descale,
        k if k_descale is None else k_descale,
        v if v_descale is None else v_descale,
        out,
        q_format,
        k_format,
        v_format,
        v_pack,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale,
        kv_block_indices,
        lut_start,
        lut_count,
        mean_k,
        mean_v,
        block_remaining,
        token_ids,
        token_start,
        token_count,
        q_tile,
        kv_tile,
        lse,
        sorted_dispatch,
        mean_v_scale,
        v_tok,
        v_tok_scale,
        mean_k_scale,
    )


@_mha_v4_fwd_sol3_launch.register_fake
def _mha_v4_fwd_sol3_launch_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    out: Tensor,
    q_format: int,
    k_format: int,
    v_format: int,
    v_pack: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: float,
    kv_block_indices: Tensor,
    lut_start: Tensor,
    lut_count: Tensor,
    mean_k: Tensor,
    mean_v: Tensor,
    block_remaining: Tensor,
    token_ids: Tensor,
    token_start: Tensor,
    token_count: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
    q_tile: int = 0,
    kv_tile: int = 0,
    sorted_dispatch: int = -1,
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    v_tok: Optional[Tensor] = None,  # noqa: UP045
    v_tok_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
) -> None:
    del q, k, v, q_descale, k_descale, v_descale, out, lse
    del q_format, k_format, v_format, v_pack
    del q_scale_mode, k_scale_mode, v_scale_mode, softmax_scale
    del kv_block_indices, lut_start, lut_count, q_tile, kv_tile
    del mean_k, mean_v, block_remaining, token_ids, token_start, token_count
    del sorted_dispatch, mean_v_scale, v_tok, v_tok_scale, mean_k_scale


def _sol3_tokens(
    block_remaining: Optional[Tensor],  # noqa: UP045
    token_ids: Optional[Tensor],  # noqa: UP045
    token_start: Optional[Tensor],  # noqa: UP045
    token_count: Optional[Tensor],  # noqa: UP045
) -> Optional[tuple[Tensor, Tensor, Tensor, Tensor]]:  # noqa: UP045
    present = (
        block_remaining is not None,
        token_ids is not None,
        token_start is not None,
        token_count is not None,
    )
    if not any(present):
        return None
    if not all(present):
        raise ValueError(
            "block_remaining, token_ids, token_start and token_count must all be set or all "
            "omitted"
        )
    return block_remaining, token_ids, token_start, token_count


def _lse_unsupported(
    q_format: AttentionFormat, v_format: AttentionFormat
) -> Optional[str]:  # noqa: UP045
    """Why MHA v4 cannot export the LSE for these operands, or None if it can.

    Individual rows still declare the store in the manifest, which the launcher checks against the
    row it dispatches: a row without it would leave the allocated buffer looking like valid data.
    """
    arch = get_gfx()
    if arch not in ("gfx942", "gfx950"):
        return f"MHA v4 LSE is not implemented on {arch}"
    if (q_format, v_format) not in _LSE_CAPABLE_QV:
        return (
            f"MHA v4 LSE is not implemented for Q={q_format.name} "
            f"V={v_format.name} yet"
        )
    return None


def _check_lse_capable(q_format: AttentionFormat, v_format: AttentionFormat) -> None:
    """Reject LSE where MHA v4 has no manifest-backed implementation."""
    reason = _lse_unsupported(q_format, v_format)
    if reason is not None:
        raise NotImplementedError(reason)


# (q_format, v_format) rows whose code object consumes the seqlens_k kernarg. Every dense source
# carries the load, but only these objects were rebuilt with it; the rest would silently attend
# over the full padded key length, so they are rejected rather than left to return a wrong answer.
# (FP8, FP8) covers both the fp8 and mxfp8 objects, which differ only by scale mode.
_KEY_LENGTHS_CAPABLE_QV = frozenset(
    {
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.FP8_E4M3, AttentionFormat.FP8_E4M3),
        (AttentionFormat.FP8_E4M3, AttentionFormat.MXFP6),
        (AttentionFormat.INT8, AttentionFormat.FP8_E4M3),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP4),
        (AttentionFormat.MXFP6, AttentionFormat.FP8_E4M3),
    }
)


def _key_lengths_capable(q_format: AttentionFormat, v_format: AttentionFormat) -> bool:
    """Whether the dense row for these operands takes per-batch key lengths.

    Asks the live GPU, as the launcher dispatches on it, not get_gfx(), which follows GPU_ARCHS.
    """
    return (
        arch_info.get_arch() in ("gfx942", "gfx950")
        and (q_format, v_format) in _KEY_LENGTHS_CAPABLE_QV
    )


def _check_key_lengths_capable(
    q_format: AttentionFormat, v_format: AttentionFormat
) -> None:
    """Reject per-batch key lengths on rows whose code object ignores them."""
    arch = get_gfx()
    if arch not in ("gfx942", "gfx950"):
        raise NotImplementedError(
            f"MHA v4 per-batch key lengths are not implemented on {arch} yet"
        )
    if not _key_lengths_capable(q_format, v_format):
        raise NotImplementedError(
            f"MHA v4 per-batch key lengths are not implemented for "
            f"Q={q_format.name} V={v_format.name} yet"
        )


def _causal_kv_tile(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    scale_modes,
    v_pack: AttentionPack,
    head_dim: int,
    causal_block: int,
    kv_splits: Union[int, str],  # noqa: UP007
    zero_means_auto: bool,
) -> int:
    """Check a causal BSHD call's arguments and return the KV tile of the row that serves it.

    zero_means_auto accepts kv_splits=0, the "auto" a launch op passes on."""
    if (
        isinstance(causal_block, bool)
        or not isinstance(causal_block, int)
        or causal_block < 1
    ):
        raise ValueError(f"causal_block must be a positive int, got {causal_block!r}")
    if kv_splits != "auto" and (
        isinstance(kv_splits, bool)
        or not isinstance(kv_splits, int)
        or kv_splits < (0 if zero_means_auto else 1)
    ):
        raise ValueError(
            f'kv_splits must be a positive int or "auto", got {kv_splits!r}'
        )
    kv_tile = _mha_v4_dense_kv_tile(
        mha_v4_operands(q_format, k_format, v_format, *scale_modes, v_pack),
        head_dim,
        1,
    )
    if kv_tile == 0:
        raise NotImplementedError(
            f"{get_gfx()} has no causal dense MHA v4 row for Q={q_format.name} "
            f"K={k_format.name} V={v_format.name} at head dimension {head_dim}; BF16 "
            "operands mask causally in THD (cu_seqlens)"
        )
    return kv_tile


def _empty_lse(q: Tensor, return_lse: bool) -> Optional[Tensor]:  # noqa: UP045
    """An FP32 ``[batch, heads, Sq]`` LSE buffer for a BSHD ``q``, or None.

    [batch, head, query] rather than q's [batch, query, head]: the kernel writes one contiguous
    row of queries per (batch, head), and derives the batch stride as heads * head stride, so this
    must stay contiguous. It is also the layout flash-attn returns, which a ring merge expects.
    """
    if not return_lse:
        return None
    return torch.empty(
        (q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32, device=q.device
    )


def _validate_gqa_heads(query_heads: int, kv_heads: int, operation: str) -> None:
    """K and V may carry fewer heads than Q; the kernel addresses them through the ratio."""
    if kv_heads == 0:
        raise ValueError(f"{operation} requires non-empty KV heads")
    if query_heads % kv_heads != 0:
        raise ValueError(
            f"{operation} requires query heads to be divisible by KV heads"
        )
    gqa_ratio = query_heads // kv_heads
    if gqa_ratio > 16 or gqa_ratio & (gqa_ratio - 1):
        raise ValueError(f"{operation} supports power-of-two GQA ratios up to 16")


_MHA_V4_MODE_NAMES = {
    MHA_V4_SPARSE_MODE: "sorted-sparse",
    MHA_V4_SOL_MODE: "Sol-Attn",
    MHA_V4_SOL3_MODE: "Sol^3",
}


def _check_block_tile(
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    operands: tuple[int, ...],
    mode: int,
    block_tile: tuple[int, int],
) -> None:
    """Refuse a geometry these operands have no `mode` row for.

    The raw entry points call this before quantizing: an MX quantizer aborts rather than raises on
    an arch without the row (the pybind path leaves g_aiter_can_throw unset), so an error raised
    afterwards would never be seen.

    A scalar query on the accepting path, not a membership test against mha_v4_block_tiles():
    this sits on the torch.compile path, where only the guarded per-Q-tile read is traceable.
    Asked for these operands rather than for any, because a geometry can be precision-specific.
    """
    q_tile, kv_tile = tuple(block_tile)
    if kv_tile > 0 and mha_v4_kv_tile_for_q_tile(q_tile, operands, mode) == kv_tile:
        return
    mode_name = _MHA_V4_MODE_NAMES[mode]
    if not mha_v4_block_tiles(operands, mode):
        raise NotImplementedError(
            f"{mode_name} MHA v4 has no {get_gfx()} row for "
            f"Q={q_format.name} K={k_format.name} V={v_format.name}"
        )
    raise ValueError(
        f"{mode_name} MHA v4 has no {q_tile}x{kv_tile} kernel on this GPU for "
        f"q={q_format.name} k={k_format.name} v={v_format.name}; those operands have "
        f"{mha_v4_block_tiles(operands, mode)} and the GPU has "
        f"{mha_v4_block_tiles_in_any_precision(mode)} in some precision"
    )


def mha_v4_packed(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    q_scale_mode: AttentionScaleMode,
    k_scale_mode: AttentionScaleMode,
    v_scale_mode: AttentionScaleMode,
    *,
    v_pack: AttentionPack = AttentionPack.DEFAULT,
    softmax_scale: Optional[float] = None,  # noqa: UP045
    out: Optional[Tensor] = None,  # noqa: UP045
    lse: Optional[Tensor] = None,  # noqa: UP045
    return_lse: bool = False,
    seqlens_k: Optional[Tensor] = None,  # noqa: UP045
    kv_block_indices: Optional[Tensor] = None,  # noqa: UP045
    lut_start: Optional[Tensor] = None,  # noqa: UP045
    lut_count: Optional[Tensor] = None,  # noqa: UP045
    mean_k: Optional[Tensor] = None,  # noqa: UP045
    mean_v: Optional[Tensor] = None,  # noqa: UP045
    block_bitmap: Optional[Tensor] = None,  # noqa: UP045
    mean_k_scale: Optional[Tensor] = None,  # noqa: UP045
    mean_v_scale: Optional[Tensor] = None,  # noqa: UP045
    block_tile: Optional[tuple[int, int]] = None,  # noqa: UP045
    kv_range_tokens: int = 0,
    mean_k_var: Optional[Tensor] = None,  # noqa: UP045
    sorted_dispatch: Optional[bool] = None,  # noqa: UP045
    mean_k_var_scale: Optional[Tensor] = None,  # noqa: UP045
    sol_tilt: Optional[tuple[int, int, Tensor]] = None,  # noqa: UP045
    causal: bool = False,
    causal_block: int = 1,
    kv_splits: Union[int, str] = 1,  # noqa: UP007
    block_remaining: Optional[Tensor] = None,  # noqa: UP045
    token_ids: Optional[Tensor] = None,  # noqa: UP045
    token_start: Optional[Tensor] = None,  # noqa: UP045
    token_count: Optional[Tensor] = None,  # noqa: UP045
    v_tok: Optional[Tensor] = None,  # noqa: UP045
    v_tok_scale: Optional[Tensor] = None,  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """Launch MHA v4 over pre-quantized BSHD operands.

    Formats, packing, and scale modes select an explicit ASM row. Packed widths and
    nonstandard K layouts are validated before launch; output is BF16 BSHD.
    Pass the ragged LUT triple to select the sorted-sparse row; omit all three
    tensors for dense. The work table is built inside the sparse custom op.
    Each LUT row lists distinct KV blocks in ascending order, as
    block_attn_mask_to_ragged_lut() builds it: the kernels stage a row in a region
    sized for the key length's blocks, and stop at the partial last block.
    With ``return_lse`` the call returns ``(out, lse)``, where ``lse`` is FP32
    ``[batch, heads, Sq]`` holding ``ln(sum exp(s - max)) + max`` over the scores the
    kernel actually computed, i.e. the QUANTIZED scores. Its error tracks the row max at
    each format's score precision: about 0.001 nats for BF16 Q/K, but 36 (MXFP6) and 153
    (MXFP4) against 1418 nats of range. That is harmless when merging ring-attention
    chunks produced by the SAME recipe, where a chunk whose row max sits far above its
    peers carries an exponentially larger merge weight. Do not use it as an absolute
    quantity (entropy, perplexity) or to merge chunks across DIFFERENT recipes, where the
    per-recipe biases stop cancelling.
    Only rows whose manifest lse column is 1 can write it; the launcher refuses the
    others.

    Adding the pooled triple (mean_k, mean_v, block_bitmap) on top of the LUT
    selects Sol-Attn instead, which corrects the blocks the LUT dropped rather
    than discarding them; aiter.ops.triton's sol_prepare() builds all six
    tensors from one mask. A row that selects nothing falls back to the
    pooled-only softmax over every block instead of to a zero tile.
    A block-granular operand also needs its pooled scale (mean_k_scale,
    mean_v_scale), which sol_prepare() returns for exactly the operands
    whose source scale could not survive pooling. An MXFP6 K is the
    exception: the kernel reads its pooled scales from inside mean_k's and
    mean_k_var's tile records, so mean_k_scale and mean_k_var_scale are
    optional and ignored there, and mean_k / mean_k_var must be views of the
    packer's records, as sol_prepare() returns them.

    block_tile names the (q_tile, kv_tile) geometry the LUT and pooled tensors
    were built for, and is required with a LUT. A LUT holds block numbers, not
    their size, so a LUT read at another KV tile attends to the wrong keys with
    every index still in range; mha_v4_block_tile(mha_v4_operands(...), mode)
    is the geometry these operands default to elsewhere. Pass 64x64
    to route at a 64-token block with a 64-row query tile as well, which costs
    throughput per token -- the same KV is re-read by four times as many query
    tiles -- and only pays off if the finer blocks drop enough attention mass.
    mha_v4_block_tiles() lists what the GPU has kernels for.

    kv_range_tokens > 0 makes Sol-Attn restart its softmax every that many keys
    within the one launch: each range gets its own running max and pooled
    correction, and the ranges merge by their log-sum-exp as a KV-split would,
    without re-reading Q or re-launching. It must be a multiple of 32 KV tiles
    and needs a row that declares kv_range; 0 is one range over the sequence.

    mean_k_var, the per-block population variance of K in mean_k's dtype, shape and
    block stride, adds the second-order term 0.5 * scale^2 * sum_d q_d^2 * var[d] to
    every pooled logit: the Gaussian estimate of a block's log-mean-exp rather than
    its Jensen lower bound q . mean_k. It needs a row that declares jensen; None is
    the uncorrected pass on the same code object. An int8 K takes it as e4m3, since
    an integer cannot hold it. A block-scaled (E8M0 1x32) K has no single unit for
    it, so there it is the dequantized variance quantized the way mean_k is, and
    mean_k_var_scale carries its scale in mean_k_scale's layout.

    sorted_dispatch orders Sol-Attn's workgroups by lut_count so the query tiles that
    compute the most blocks exactly (a forced sink row, say) start first instead of
    trailing the grid. A 256-row query tile goes heaviest first in a few coarse levels,
    raster order within each; a 64-row one, which leans on neighbouring tiles sharing a
    head's K/V in L2, starts the tiles computing at least 90% of the blocks exactly and
    then runs head by head, heaviest first within each. AITER_MHA_V4_WORK_ORDER overrides
    the order, and the output is identical whichever it is. None sorts wherever the row declares sorted,
    False keeps raster order, True requires it.

    v_pack names V's layout within v_format, and mean_v's with it. An MXFP4 or MXFP6 V packed
    by quantize_v_mxfp4_fp6_p / quantize_v_mxfp6_fp6_p is AttentionPack.V_FOR_FP6_P; those
    rows take an FP6 P operand and serve LSE, ragged KV, KV ranges, the Jensen term and sorted
    dispatch in every block-sparse mode.

    sol_tilt, (rank, plane stride in bytes, shift), adds the low-rank pooled value tilt (PoC) on
    a tilt-enabled Sol row. aiter.ops.triton.attention.sol_tilt.sol_tilt_factors returns it with the
    factor planes; shift is a one-element int32 device tensor the kernel reads itself, so
    building the factors needs no host sync. The i8fp8 row takes sol_tilt_planes' planes and
    sol_tilt_valu_params' two-element tensor as shift, and the f8f6, f6f6 and f6f4 rows its
    four-element one, which adds the V and V-scale plane strides; the mxfp4 row's five-element one
    adds its K-scale plane stride after them. The mxfp8, bf16fp8 and bf16 rows take
    sol_tilt_scaled_params' three-element tensor: the same value shift and score multiplier, plus
    the row's second plane stride.

    causal masks a dense launch as mha_v4 describes, in blocks of causal_block tokens, on the
    operands' causal row. kv_splits then cuts every work-group's key walk into that many slices
    inside the one launch, merged by their LSE; "auto", or 0 across a launch op, is
    mha_v4_kv_splits(causal=True).

    Passing block_remaining, token_ids, token_start and token_count with the LUT and
    mean_k / mean_v, and no block_bitmap, selects Sol^3 (mode 4) instead. The LUT holds the
    Full blocks. token_ids[token_start[w]:][:token_count[w]] are the keys work item w computes
    exactly besides them, and block_remaining, uint8 (work items, ts_kv * ceil(blocks / ts_kv)),
    holds per block the keys not computed exactly, which weight its pooled column (0 on the LUT).
    aiter.ops.triton.attention.sol3_route.sol3_prepare() builds them all. Sol^3 rows take no
    K variance, tilt or KV ranges; sorted_dispatch orders by exact blocks plus gathered key tiles.
    The MXFP6 row's V shares a scale over 32 keys, so its token pass cannot gather V's rows: it
    takes mean_v_scale as the Sol-Attn MX rows do, plus v_tok, an FP8 E4M3 copy of V in BSHD, and
    v_tok_scale, one E8M0 byte per (batch, key head, channel), from quantize_v_fp8_e8m0(). Its
    MXFP6 K keeps the pooled scales inline in mean_k, so it takes no mean_k_scale; the MXFP8
    row's K takes its pooled scales in mean_k_scale as Sol-Attn's does.
    """
    lut = _packed_lut_triple(kv_block_indices, lut_start, lut_count)
    sol3 = _sol3_tokens(block_remaining, token_ids, token_start, token_count)
    if sol3 is None:
        pooled = _sol_attn_triple(mean_k, mean_v, block_bitmap)
    else:
        pooled = None
        if mean_k is None or mean_v is None or block_bitmap is not None:
            raise ValueError(
                "Sol^3 takes mean_k and mean_v with its token tensors, and block_remaining in "
                "place of block_bitmap"
            )
        if lut is None:
            raise ValueError(
                "Sol^3 MHA v4 needs the ragged LUT triple of its Full blocks"
            )
        if (
            mean_k_var is not None
            or mean_k_var_scale is not None
            or sol_tilt is not None
            or kv_range_tokens
        ):
            raise ValueError("Sol^3 MHA v4 rows take no K variance, tilt or KV ranges")
        v_block_scaled = v_scale_mode == AttentionScaleMode.E8M0_PER_1X32
        if (mean_v_scale is not None, v_tok is not None, v_tok_scale is not None) != (
            v_block_scaled,
        ) * 3:
            raise ValueError(
                "Sol^3 takes mean_v_scale, v_tok and v_tok_scale exactly when V is block-scaled"
            )
        k_needs_pooled_scale = (
            k_scale_mode == AttentionScaleMode.E8M0_PER_1X32
            and AttentionFormat(k_format) != AttentionFormat.MXFP6
        )
        if (mean_k_scale is not None) != k_needs_pooled_scale:
            raise ValueError(
                "Sol^3 takes mean_k_scale exactly when K is block-scaled and not MXFP6, whose "
                "pooled scales sit in mean_k"
            )
    if sol_tilt is not None and pooled is None:
        raise ValueError(
            "sol_tilt corrects the Sol-Attn pooled values; it needs the pooled triple"
        )
    if mean_k_var is not None and pooled is None:
        raise ValueError(
            "mean_k_var corrects the Sol-Attn pooled logits; it needs the pooled triple "
            "(mean_k, mean_v, block_bitmap)"
        )
    if mean_k_var_scale is not None and mean_k_var is None:
        raise ValueError("mean_k_var_scale is mean_k_var's scale; it needs mean_k_var")
    if sorted_dispatch and pooled is None and sol3 is None:
        raise ValueError(
            "sorted_dispatch orders the Sol-Attn launch; it needs the pooled triple "
            "(mean_k, mean_v, block_bitmap)"
        )
    if kv_range_tokens and pooled is None:
        raise ValueError(
            "kv_range_tokens resets the Sol-Attn pooled correction per range; "
            "it needs the pooled triple (mean_k, mean_v, block_bitmap)"
        )
    if pooled is not None and lut is None:
        raise ValueError(
            "Sol-Attn MHA v4 needs the ragged LUT triple as well: the pooled pass corrects the "
            "blocks the LUT did not compute exactly, so it has no meaning without one"
        )
    if lut is not None and block_tile is None:
        raise ValueError(
            "a LUT records block numbers, not how many keys a block spans, so pass the "
            "block_tile=(q_tile, kv_tile) it was built for; mha_v4_block_tiles() lists the "
            "geometries these operands have"
        )
    if (
        pooled is None
        and sol3 is None
        and (mean_k_scale is not None or mean_v_scale is not None)
    ):
        raise ValueError(
            "a pooled scale only describes a pooled operand: pass mean_k / mean_v / block_bitmap "
            "alongside it"
        )
    if sol3 is None and (v_tok is not None or v_tok_scale is not None):
        raise ValueError(
            "v_tok and v_tok_scale feed the Sol^3 token pass; they need its tensors"
        )
    if return_lse:
        _check_lse_capable(q_format, v_format)
    _validate_pack_contract(v_format, v_pack)
    scale_modes = (q_scale_mode, k_scale_mode, v_scale_mode)
    _validate_scale_recipe(q_format, k_format, v_format, scale_modes)

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("MHA v4 expects BSHD Q, K, and V tensors")
    batch, query_length, query_heads, _ = q.shape
    if k.shape[0] != batch or v.shape[0] != batch:
        raise ValueError("Q, K, and V must have the same batch size")
    if k.shape[1] != v.shape[1] or k.shape[2] != v.shape[2]:
        raise ValueError("K and V must have matching sequence and head dimensions")
    _validate_gqa_heads(query_heads, k.shape[2], "MHA v4")
    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("MHA v4 expects GPU tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q, K, and V must be on the same device")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("Q, K, and V must have contiguous last dimensions")

    # V is the only operand carrying the logical head dim in its last axis; Q/K carry packed ones.
    logical_head_dim = v.shape[-1]
    _check_head_dim(
        logical_head_dim,
        q_format,
        v_format,
        lut is not None,
        "MHA v4",
        q_scale_mode == AttentionScaleMode.E8M0_PER_1X32,
    )
    expected_q_width = _packed_qk_width(q_format, logical_head_dim)
    if q.shape[-1] != expected_q_width or k.shape[-1] != expected_q_width:
        raise ValueError(
            f"{q_format.name} Q/K must have packed width {expected_q_width}"
        )
    if q_format == AttentionFormat.MXFP4:
        # The MXFP4 K producer tiles 128 tokens whatever KV tile the kernel runs.
        tiles = (k.shape[1] + 127) // 128
        row_bytes = logical_head_dim // 2
        head_stride = tiles * 128 * row_bytes
        expected_k_stride = (k.shape[2] * head_stride, row_bytes, head_stride, 1)
        if k.stride() != expected_k_stride:
            raise ValueError("MXFP4 K must use the coalesced MHA v4 tile layout")
    elif logical_head_dim == MHA_V4_HD256 and _is_fp8_format(q_format):
        # Its scales ride inside the 64-token records, so a natural BSHD K would run unscaled.
        head_stride = mxfp8_hd256_k_tiles(k.shape[1]) * MHA_V4_MXFP8_HD256_K_TILE_BYTES
        expected_k_stride = (
            k.shape[2] * head_stride,
            MHA_V4_MXFP8_HD256_K_ROW_BYTES,
            head_stride,
            1,
        )
        if k.stride() != expected_k_stride:
            raise ValueError(
                "hd256 MXFP8 K must be the record view from mxfp8_k_view_hd256"
            )

    if softmax_scale is None:
        softmax_scale = logical_head_dim**-0.5
    slices = 1
    if causal:
        if lut is not None:
            raise NotImplementedError(
                "causal MHA v4 does not combine with a block LUT yet"
            )
        kv_tile = _causal_kv_tile(
            q_format,
            k_format,
            v_format,
            scale_modes,
            v_pack,
            logical_head_dim,
            causal_block,
            kv_splits,
            zero_means_auto=True,
        )
        if kv_splits in ("auto", _KV_SPLITS_AT_LAUNCH):
            slices = mha_v4_kv_splits(
                batch,
                query_length,
                query_heads,
                k.shape[1],
                q.device,
                q_format=q_format,
                causal=True,
            )
        elif kv_splits > max(k.shape[1] // kv_tile, 1):
            raise ValueError(
                f"kv_splits={kv_splits} must leave every slice of the longest key walk at "
                f"least one {kv_tile}-key tile: at most {max(k.shape[1] // kv_tile, 1)} for "
                f"key length {k.shape[1]}"
            )
        else:
            slices = kv_splits
    elif causal_block != 1 or kv_splits != 1:
        raise ValueError(
            "causal_block and kv_splits shape mha_v4_packed's causal launch; pass causal=True"
        )
    if seqlens_k is not None:
        if kv_block_indices is not None:
            raise NotImplementedError(
                "sorted-sparse MHA v4 does not accept per-batch key lengths yet"
            )
        _check_key_lengths_capable(q_format, v_format)
        if seqlens_k.dtype != torch.int32 or seqlens_k.device != q.device:
            raise ValueError(
                "seqlens_k must be an int32 tensor on the same device as Q"
            )
        if seqlens_k.numel() < batch:
            raise ValueError("seqlens_k needs one entry per batch")
        if not seqlens_k.is_contiguous():
            raise ValueError("seqlens_k must be contiguous")
    if out is None:
        out = torch.empty(
            (batch, query_length, query_heads, logical_head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
    elif out.shape != (batch, query_length, query_heads, logical_head_dim):
        raise ValueError("out has the wrong shape for MHA v4")
    elif out.dtype != torch.bfloat16 or out.device != q.device:
        raise ValueError("out must be a BF16 tensor on the same device as Q")

    if lse is None or not return_lse:
        lse = _empty_lse(q, return_lse)

    # A BF16 operand is its own (unread) descale. Passed twice, a compiled caller's fused
    # producer of that operand would be materialised once per argument.
    launch_args = (
        q,
        k,
        v,
        None if q_descale is q else q_descale,
        None if k_descale is k else k_descale,
        None if v_descale is v else v_descale,
        out,
        int(q_format),
        int(k_format),
        int(v_format),
        int(v_pack),
        int(q_scale_mode),
        int(k_scale_mode),
        int(v_scale_mode),
        softmax_scale,
    )
    if lut is None and slices == 1:
        _mha_v4_fwd_launch(
            *launch_args, seqlens_k, lse, causal_block if causal else 0, 1
        )
    elif lut is None:
        # The launcher writes slice i of batch b as batch b * slices + i of the partials, the
        # layout lse_merge folds.
        partial_out = out.new_empty((batch * slices, *out.shape[1:]))
        partial_lse = torch.empty(
            (batch * slices, query_heads, query_length),
            dtype=torch.float32,
            device=q.device,
        )
        _mha_v4_fwd_launch(
            *launch_args[:6],
            partial_out,
            *launch_args[7:],
            seqlens_k,
            partial_lse,
            causal_block,
            slices,
        )
        _merge_kv_splits(partial_out, partial_lse, out, lse)
    else:
        if sol3 is not None:
            mode = MHA_V4_SOL3_MODE
        elif pooled is not None:
            mode = MHA_V4_SOL_MODE
        else:
            mode = MHA_V4_SPARSE_MODE
        mode_name = _MHA_V4_MODE_NAMES[mode]
        operands = mha_v4_operands(
            q_format,
            k_format,
            v_format,
            q_scale_mode,
            k_scale_mode,
            v_scale_mode,
            v_pack,
        )
        q_tile, kv_tile = tuple(block_tile)
        _check_block_tile(q_format, k_format, v_format, operands, mode, block_tile)
        if k.shape[1] % kv_tile != 0 and not _mha_v4_ragged_kv_from_manifest(
            q_tile, kv_tile, *operands, mode
        ):
            raise ValueError(
                f"{mode_name} MHA v4 requires key length padded to a "
                f"multiple of {kv_tile} for q={q_format.name} k={k_format.name} "
                f"v={v_format.name} at {q_tile}x{kv_tile}"
            )
        if sol3 is not None:
            _mha_v4_fwd_sol3_launch(
                *launch_args,
                *lut,
                mean_k,
                mean_v,
                *sol3,
                lse,
                q_tile,
                kv_tile,
                -1 if sorted_dispatch is None else int(bool(sorted_dispatch)),
                mean_v_scale,
                v_tok,
                v_tok_scale,
                mean_k_scale,
            )
            # The pooled pass folds ln(kv_tile) out of the LSE as Sol-Attn's does.
            if lse is not None:
                lse.add_(math.log(kv_tile))
        elif pooled is None:
            _mha_v4_fwd_sparse_launch(*launch_args, *lut, lse, q_tile, kv_tile)
        else:
            _mha_v4_fwd_sol_launch(
                *launch_args,
                *lut,
                *pooled,
                lse,
                mean_k_scale,
                mean_v_scale,
                q_tile,
                kv_tile,
                kv_range_tokens,
                mean_k_var,
                -1 if sorted_dispatch is None else int(bool(sorted_dispatch)),
                mean_k_var_scale,
                *(sol_tilt or (0, 0, None)),
            )
            # The Sol-Attn rows return ln(L) - ln(kv_tile). A constant cancels in a ring merge of
            # Sol-Attn ranks, but merging against a dense row's or flash-attn's LSE would misweight
            # this rank by kv_tile, so restore the true log-sum-exp here.
            if lse is not None:
                lse.add_(math.log(kv_tile))
    if return_lse:
        return out, lse
    return out


@_launch_op("aiter::mha_v4_launch_mxfp4_coalesced_v3")
def _launch_mxfp4_coalesced(
    q: Tensor,
    q_descale: Tensor,
    k_data: Tensor,
    k_descale: Tensor,
    v_data: Tensor,
    v_descale: Tensor,
    out: Tensor,
    v_format: int,
    v_pack: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    resolved_v_format = AttentionFormat(v_format)
    resolved_v_pack = AttentionPack(v_pack)
    k = mxfp4_k_view(k_data, k_descale)
    v = (
        v_data
        if _is_fp8_format(resolved_v_format)
        else mxfp4_v_view(v_data, v_descale, k.shape[1])
    )
    scale_modes = scale_modes_for_formats(
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
        resolved_v_format,
    )
    mha_v4_packed(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat.MXFP4,
        AttentionFormat.MXFP4,
        resolved_v_format,
        *scale_modes,
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
        return_lse=lse is not None,
        v_pack=resolved_v_pack,
        seqlens_k=seqlens_k,
        causal=causal_block > 0,
        causal_block=max(causal_block, 1),
        kv_splits=kv_splits,
    )


@_launch_mxfp4_coalesced.register_fake
def _launch_mxfp4_coalesced_fake(
    q: Tensor,
    q_descale: Tensor,
    k_data: Tensor,
    k_descale: Tensor,
    v_data: Tensor,
    v_descale: Tensor,
    out: Tensor,
    v_format: int,
    v_pack: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    del q, q_descale, k_data, k_descale, v_data, v_descale, out
    del v_format, v_pack, softmax_scale, seqlens_k, lse
    del causal_block, kv_splits


@_launch_op("aiter::mha_v4_launch_mxfp6_v3")
def _launch_mxfp6(
    q: Tensor,
    q_descale: Tensor,
    k_raw: Tensor,
    k_descale_raw: Tensor,
    v_data: Tensor,
    v_descale: Tensor,
    out: Tensor,
    sequence_k: int,
    heads: int,
    v_format: int,
    v_pack: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    resolved_v_format = AttentionFormat(v_format)
    resolved_v_pack = AttentionPack(v_pack)
    # Q is always FP6 here, so its packed width names the head dim; MXFP4 V arrives as a flat buffer.
    head_dim = (
        _MHA_V4_BASE_HEAD_DIM * q.shape[-1] // _PACKED_QK_WIDTH[AttentionFormat.MXFP6]
    )
    k, k_descale = _MXFP6_K_VIEWS[head_dim](
        k_raw, k_descale_raw, q.shape[0], sequence_k, heads
    )
    v = (
        mxfp4_v_view(v_data, v_descale, sequence_k)
        if resolved_v_format == AttentionFormat.MXFP4
        else v_data
    )
    scale_modes = scale_modes_for_formats(
        AttentionFormat.MXFP6,
        AttentionFormat.MXFP6,
        resolved_v_format,
    )
    mha_v4_packed(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat.MXFP6,
        AttentionFormat.MXFP6,
        resolved_v_format,
        *scale_modes,
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
        return_lse=lse is not None,
        v_pack=resolved_v_pack,
        seqlens_k=seqlens_k,
        causal=causal_block > 0,
        causal_block=max(causal_block, 1),
        kv_splits=kv_splits,
    )


@_launch_mxfp6.register_fake
def _launch_mxfp6_fake(
    q: Tensor,
    q_descale: Tensor,
    k_raw: Tensor,
    k_descale_raw: Tensor,
    v_data: Tensor,
    v_descale: Tensor,
    out: Tensor,
    sequence_k: int,
    heads: int,
    v_format: int,
    v_pack: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    del q, q_descale, k_raw, k_descale_raw, v_data, v_descale
    del sequence_k, heads, v_format, v_pack, softmax_scale, seqlens_k, lse
    del causal_block, kv_splits
    del out


@_launch_op("aiter::mha_v4_launch_mxfp8_hd256")
def _launch_mxfp8_hd256(
    q: Tensor,
    q_descale: Tensor,
    k_records: Tensor,
    k_descale: Tensor,
    v: Tensor,
    v_descale: Tensor,
    out: Tensor,
    sequence_k: int,
    heads: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    # The record view is built here, behind the op boundary, as the MXFP6 launcher does its own.
    mha_v4_packed(
        q,
        mxfp8_k_view_hd256(k_records, q.shape[0], sequence_k, heads),
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat.FP8_E4M3,
        AttentionFormat.FP8_E4M3,
        AttentionFormat.FP8_E4M3,
        *_MXFP8_SCALE_MODES,
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
        return_lse=lse is not None,
        seqlens_k=seqlens_k,
        causal=causal_block > 0,
        causal_block=max(causal_block, 1),
        kv_splits=kv_splits,
    )


@_launch_mxfp8_hd256.register_fake
def _launch_mxfp8_hd256_fake(
    q: Tensor,
    q_descale: Tensor,
    k_records: Tensor,
    k_descale: Tensor,
    v: Tensor,
    v_descale: Tensor,
    out: Tensor,
    sequence_k: int,
    heads: int,
    softmax_scale: float,
    seqlens_k: Optional[Tensor],  # noqa: UP045
    lse: Optional[Tensor],  # noqa: UP045
    causal_block: int = 0,
    kv_splits: int = 1,
) -> None:
    del q, q_descale, k_records, k_descale, v, v_descale, out
    del sequence_k, heads, softmax_scale, seqlens_k, lse
    del causal_block, kv_splits


@_launch_op("aiter::mha_v4_merge_kv_splits")
def _merge_kv_splits(
    partial_out: Tensor,
    partial_lse: Tensor,
    out: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
) -> None:
    lse_merge(partial_out, partial_lse, out, lse)


@_merge_kv_splits.register_fake
def _merge_kv_splits_fake(
    partial_out: Tensor,
    partial_lse: Tensor,
    out: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
) -> None:
    del partial_out, partial_lse, out, lse


# Recipes whose operands quantize to plain BSHD tensors under per-tensor scales, so a key range is
# a view of them. The MX recipes pack K and V in tiles and pad their block scales past the sequence,
# neither of which a range of rows can be cut from. Quantizing before the split also keeps the
# scales global, and with them the LSE bias the same in every range, so it cancels in the merge;
# quantized per range, FP8 moves it by up to 0.75 nats between ranges.
_KV_SPLIT_RECIPES = frozenset(
    {
        _RawRecipeKind.BF16,
        _RawRecipeKind.BF16_FP8,
        _RawRecipeKind.INT8_FP8,
        _RawRecipeKind.FP8,
    }
)


def mha_v4_kv_splits(
    batch: int,
    query_length: int,
    query_heads: int,
    key_length: int,
    device: Optional[torch.device] = None,  # noqa: UP045
    *,
    ragged: bool = False,
    q_format: AttentionFormat = AttentionFormat.BF16,
    causal: bool = False,
) -> int:
    """The KV split count mha_v4(kv_splits="auto") uses for these shapes on `device`.

    A dense launch runs one work-group per (batch, head, 256-row query tile), so a short
    sequence with few heads leaves most CUs idle: [1, 4352, 3] fills 51 of MI355X's 256.
    The CU count is the device's own, so each SKU and partition mode gets its own split.
    Splitting the keys into n ranges folded into the batch multiplies the grid by n at the cost
    of a merge pass. A grid of at most half a wave takes the largest n that divides the key
    length, still fits the grid in one wave and leaves each range at least
    _MHA_V4_MIN_KV_SPLIT_TOKENS keys. Only with no such divisor, at batch 1 and when `ragged`
    (operands whose dense row takes per-batch key lengths), does it take the largest n that fits
    and let the last range take the remainder.

    A larger grid ends on a partly busy round, which costs nearly a full one: [1, 21890, 3]
    is 258 work-groups, two rounds for 1.01 rounds of work. Splitting shrinks that last round,
    so these grids take the n with the least modelled time: rounds (the last one at
    _MHA_V4_PARTIAL_ROUND_FLOOR plus its fill) times the keys of the longest range, plus the
    merge. The merge is worth more keys for an 8-bit `q_format` (INT8/FP8 and FP8/FP8), whose
    rows walk a key faster, and past batch 1, where each split also copies the queries. The
    same divisor and ragged rules decide which n are candidates.

    `causal` answers for a causal BSHD launch, whose row slices each work-group's key walk
    itself: a count has nothing to divide and costs no copy, `ragged` is not read, and
    `q_format` only tells the MXFP8 row (FP8 Q), whose slower keys make the same rounds and
    merge cheaper next to its walk. A grid that fits the CUs takes as long as its heaviest
    work-group, the one that walks every key, and n slices cut that walk n times, down to the
    time the CUs need for all the work together. Slices past the CU count wait for a later
    round. The count with the least walk plus rounds plus merge wins, so a grid that already
    loads the GPU stays whole.
    """
    work_groups = max(batch * query_heads * -(-query_length // _MHA_V4_Q_TILE), 1)
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    if causal:
        rows = batch * query_length * query_heads
        most = min(
            _MHA_V4_MAX_CAUSAL_KV_SPLITS,
            key_length // _MHA_V4_MIN_CAUSAL_SLICE_TOKENS,
        )
        # A query tile walks key_length - query_length / 2 keys on average.
        shared = (
            _MHA_V4_CAUSAL_LOAD
            * work_groups
            * (key_length - min(query_length, key_length) / 2)
            / cus
        )
        key_time = _MHA_V4_CAUSAL_FP8_KEY_TIME if q_format in _FP8_FORMATS else 1.0
        best, best_cost = 1, max(float(key_length), shared)
        for n in range(2, most + 1):
            cost = (
                max(key_length / n, shared)
                + (
                    _MHA_V4_CAUSAL_ROUND_KEYS * (-(-work_groups * n // cus) - 1)
                    + _MHA_V4_CAUSAL_MERGE_KEYS
                    + _MHA_V4_CAUSAL_MERGE_KEYS_PER_ROW * rows * n
                )
                / key_time
            )
            if cost < best_cost:
                best, best_cost = n, cost
        return best
    if 2 * work_groups > cus:
        most = min(
            _MHA_V4_MAX_AUTO_KV_SPLITS, key_length // _MHA_V4_MIN_KV_SPLIT_TOKENS
        )
        merge = _kv_split_merge(batch, query_length, query_heads, q_format)
        best, best_cost = 1, None
        # A plain loop: Dynamo cannot trace min() with a key function under fullgraph.
        for n in range(1, max(most, 1) + 1):
            if key_length % n and not (ragged and batch == 1):
                continue
            cost = _kv_split_cost(work_groups, n, key_length, cus, merge)
            if best_cost is None or cost < best_cost:
                best, best_cost = n, cost
        return best
    most = min(cus // work_groups, key_length // _MHA_V4_MIN_KV_SPLIT_TOKENS)
    for splits in range(most, 1, -1):
        if key_length % splits == 0:
            return splits
    # A remainder builds seqlens_k with two kernels per call (~3 us replayed, ~14 us of host
    # time), and past batch 1 the ranges stop being a view of K and V, whose copy costs more than
    # splitting gains. On MI355X a divisor above half the fit was faster both replayed and eager;
    # below half, replayed BF16 gained up to 17 us from the extra splits, but eager calls and
    # replayed FP8 still favoured the divisor.
    if ragged and batch == 1:
        return max(most, 1)
    return 1


def _kv_split_merge(
    batch: int, query_length: int, query_heads: int, q_format: AttentionFormat
) -> float:
    """The merge of one split, in keys of a work-group's KV loop."""
    merge = _MHA_V4_MERGE_KEYS_PER_ROW * batch * query_length * query_heads
    if q_format in _MHA_V4_MERGE_8BIT_QK_FORMATS:
        merge *= _MHA_V4_MERGE_SCALE_8BIT_QK
    if batch > 1:
        merge *= _MHA_V4_MERGE_SCALE_BATCHED
    return merge


def _kv_split_cost(
    work_groups: int, splits: int, key_length: int, cus: int, merge: float
) -> float:
    """Modelled time of a grid whose keys are split into `splits` ranges: rounds (the last one at
    _MHA_V4_PARTIAL_ROUND_FLOOR plus its fill) times the keys of the longest range, plus the merge.
    """
    rounds, tail = divmod(work_groups * splits, cus)
    if tail:
        rounds += (
            _MHA_V4_PARTIAL_ROUND_FLOOR + (1 - _MHA_V4_PARTIAL_ROUND_FLOOR) * tail / cus
        )
    longest = key_length - (splits - 1) * (key_length // splits)
    return rounds * longest + (merge * splits if splits > 1 else 0.0)


def _lone_tail_kv_splits(
    batch: int,
    query_length: int,
    query_heads: int,
    key_length: int,
    device: Optional[torch.device],  # noqa: UP045
    ragged: bool,
    q_format: AttentionFormat,
) -> int:
    """Key ranges for a last, partial query tile run apart under kv_splits="auto", or 1.

    When the whole 256-row tiles cover at least one round of the CUs, the partial tile adds a round of
    its own: a few work-groups walk every key while the rest of the GPU idles ([1, 65664, 3] on
    256 CUs: 768 work-groups, then 3). Splitting every tile shrinks that round only in
    proportion. Running the whole tiles in one launch and the tail rows in a second, their keys
    in ranges that fill the GPU, removes it. Taken where the model gives that less time than
    mha_v4_kv_splits() for the whole grid; batch 1 only, where the tail rows are a view.
    """
    tail_rows = query_length % _MHA_V4_Q_TILE
    whole = query_heads * (query_length // _MHA_V4_Q_TILE)
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    if batch != 1 or not tail_rows or whole < cus:
        return 1
    kwargs = {"ragged": ragged, "q_format": q_format}
    ranges = mha_v4_kv_splits(1, tail_rows, query_heads, key_length, device, **kwargs)
    if ranges == 1:
        return 1
    splits = mha_v4_kv_splits(
        1, query_length, query_heads, key_length, device, **kwargs
    )
    split_cost = _kv_split_cost(
        whole + query_heads,
        splits,
        key_length,
        cus,
        _kv_split_merge(1, query_length, query_heads, q_format),
    )
    tail_cost = _kv_split_cost(whole, 1, key_length, cus, 0.0) + _kv_split_cost(
        query_heads,
        ranges,
        key_length,
        cus,
        _kv_split_merge(1, tail_rows, query_heads, q_format),
    )
    return ranges if tail_cost < split_cost else 1


def _auto_kv_splits(
    q: Tensor,
    k: Tensor,
    q_format: AttentionFormat,
    v_format: AttentionFormat,
    return_lse: bool,
) -> int:
    """The count kv_splits="auto" takes: mha_v4_kv_splits()'s, or -n to run a lone tail tile
    apart over n key ranges (not with an LSE, whose rows a second launch cannot write in place).
    """
    shape = (q.shape[0], q.shape[1], q.shape[2], k.shape[1], q.device)
    ragged = _key_lengths_capable(q_format, v_format)
    if not return_lse:
        ranges = _lone_tail_kv_splits(*shape, ragged, q_format)
        if ranges > 1:
            return -ranges
    return mha_v4_kv_splits(*shape, ragged=ragged, q_format=q_format)


def _resolve_kv_splits(
    kv_splits: Union[int, str],  # noqa: UP007
    recipe: _RawRecipePlan,
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    q: Tensor,
    k: Tensor,
    sparse: bool,
    key_lengths: bool,
    return_lse: bool,
) -> int:
    capable = recipe.kind in _KV_SPLIT_RECIPES and (
        recipe.kind != _RawRecipeKind.FP8 or _is_fp8_format(v_format)
    )
    if kv_splits == "auto":
        # The ranges are merged by their LSE, so auto splits wherever the LSE gate admits these
        # operands rather than naming an arch: lifting that gate for an arch enables both.
        if (
            not capable
            or sparse
            or key_lengths
            or _lse_unsupported(q_format, v_format) is not None
        ):
            return 1
        if torch.compiler.is_compiling():
            return _KV_SPLITS_AT_LAUNCH
        return _auto_kv_splits(q, k, q_format, v_format, return_lse)
    if isinstance(kv_splits, bool) or not isinstance(kv_splits, int) or kv_splits < 1:
        raise ValueError(
            f'kv_splits must be a positive int or "auto", got {kv_splits!r}'
        )
    if kv_splits == 1:
        return 1
    if sparse:
        raise NotImplementedError("kv_splits does not combine with block_mask yet")
    if key_lengths:
        raise NotImplementedError("kv_splits does not combine with seqlens_k yet")
    if not capable:
        raise NotImplementedError(
            f"kv_splits is implemented for per-tensor operands (BF16, BF16/FP8, INT8/FP8 and "
            f"FP8/FP8), not recipe {recipe.kind.name} with V {v_format.name}"
        )
    _check_lse_capable(q_format, v_format)
    # A range shorter than a KV tile still costs a whole tile, so splitting past one tile per
    # range adds work-groups and merge traffic without adding parallelism. The merge also unrolls
    # over the count, whose compile time grows steeply with it (13 s cold at 128 on MI355X).
    kv_tile = _mha_v4_dense_kv_tile(
        mha_v4_operands(
            q_format, k_format, v_format, *recipe.scale_modes, recipe.v_pack
        ),
        q.shape[-1],
    )
    if kv_tile == 0:
        raise NotImplementedError(
            f"{get_gfx()} has no dense MHA v4 row for Q={q_format.name} "
            f"K={k_format.name} V={v_format.name} to split"
        )
    most = max(k.shape[1] // kv_tile, 1)
    if kv_splits > most:
        raise ValueError(
            f"kv_splits={kv_splits} must leave every key range at least one {kv_tile}-key "
            f"tile: at most {most} for key length {k.shape[1]}"
        )
    if not _key_lengths_capable(q_format, v_format) and k.shape[1] % kv_splits:
        raise ValueError(
            f"kv_splits={kv_splits} must divide the key length {k.shape[1]} for "
            f"Q={q_format.name} V={v_format.name}, whose dense row takes no per-batch key "
            "lengths to end a shorter range with"
        )
    return kv_splits


def _repeat_queries(t: Tensor, splits: int) -> Tensor:
    """[B, Sq, H, D] -> [B * splits, Sq, H, D], row b * splits + i = b; a view when B is 1."""
    return (
        t.unsqueeze(1)
        .expand(t.shape[0], splits, *t.shape[1:])
        .reshape(-1, *t.shape[1:])
    )


def _fold_key_ranges(t: Tensor, splits: int) -> Tensor:
    """[B, Sk, H, D] -> [B * splits, span, H, D], row b * splits + i = range i of b.

    Range i starts at key i * (Sk // splits) and is span = Sk - (splits - 1) * (Sk // splits)
    keys long, so the ranges overlap by the remainder and the last one ends at Sk; when the
    splits do not divide Sk, _key_range_lengths cuts every other range back to Sk // splits. A
    view when B is 1 or the splits divide Sk, and a copy otherwise.
    """
    step = t.shape[1] // splits
    span = t.shape[1] - (splits - 1) * step
    # unfold rather than as_strided: Dynamo cannot trace the storage_offset() the latter needs.
    ranges = t.unfold(1, span, step).movedim(-1, 2)
    return ranges.reshape(-1, span, *t.shape[2:])


def _key_range_lengths(
    batch: int, splits: int, key_length: int, device: torch.device
) -> Optional[Tensor]:  # noqa: UP045
    """The seqlens_k ending each range of _fold_key_ranges, or None when they all end at span."""
    step = key_length // splits
    if key_length == step * splits:
        return None
    lengths = torch.full((batch * splits,), step, dtype=torch.int32, device=device)
    lengths[splits - 1 :: splits] = key_length - (splits - 1) * step
    return lengths


# The count _resolve_kv_splits returns for kv_splits="auto" under torch.compile: picked at launch.
_KV_SPLITS_AT_LAUNCH = 0


def _split_kv_launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    q_scale_mode: AttentionScaleMode,
    k_scale_mode: AttentionScaleMode,
    v_scale_mode: AttentionScaleMode,
    softmax_scale: Optional[float],  # noqa: UP045
    v_pack: AttentionPack,
    splits: int,
    out: Tensor,
    lse: Optional[Tensor],  # noqa: UP045
) -> None:
    """Attention over `splits` key ranges run as extra batches of one launch, merged by their LSE.

    A None descale is a BF16 operand, which is its own (unread) descale and follows the fold.
    A negative count -n runs the whole query tiles unsplit and the tail rows over n ranges.
    """
    if splits == _KV_SPLITS_AT_LAUNCH:
        splits = _auto_kv_splits(q, k, q_format, v_format, lse is not None)
    if splits < 0:
        whole = q.shape[1] // _MHA_V4_Q_TILE * _MHA_V4_Q_TILE
        for rows, count in ((slice(None, whole), 1), (slice(whole, None), -splits)):
            _split_kv_launch(
                q[:, rows],
                k,
                v,
                q_descale,
                k_descale,
                v_descale,
                q_format,
                k_format,
                v_format,
                q_scale_mode,
                k_scale_mode,
                v_scale_mode,
                softmax_scale,
                v_pack,
                count,
                out[:, rows],
                None,
            )
        return
    if splits == 1:
        mha_v4_packed(
            q,
            k,
            v,
            q if q_descale is None else q_descale,
            k if k_descale is None else k_descale,
            v if v_descale is None else v_descale,
            q_format,
            k_format,
            v_format,
            q_scale_mode,
            k_scale_mode,
            v_scale_mode,
            softmax_scale=softmax_scale,
            out=out,
            lse=lse,
            return_lse=lse is not None,
            v_pack=v_pack,
        )
        return
    q_split = _repeat_queries(q, splits)
    k_split = _fold_key_ranges(k, splits)
    v_split = _fold_key_ranges(v, splits)
    partial_out, partial_lse = mha_v4_packed(
        q_split,
        k_split,
        v_split,
        q_split if q_descale is None else q_descale,
        k_split if k_descale is None else k_descale,
        v_split if v_descale is None else v_descale,
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale=softmax_scale,
        return_lse=True,
        seqlens_k=_key_range_lengths(q.shape[0], splits, k.shape[1], q.device),
        v_pack=v_pack,
    )
    _merge_kv_splits(partial_out, partial_lse, out, lse)


@torch.library.custom_op("aiter::mha_v4_split_kv", mutates_args=())
def _split_kv_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    q_format: int,
    k_format: int,
    v_format: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: Optional[float],  # noqa: UP045
    v_pack: int,
    splits: int,
    return_lse: bool,
) -> tuple[Tensor, Tensor]:
    """_split_kv_launch as one op, so a compiled graph sees neither the count nor the ranges.

    Traced, the count and the range lengths depend on the key length, so a graph with a dynamic
    sequence would guard on it and recompile per length, and the auto pick's arithmetic on its
    symbolic size breaks the graph. Here the sizes are concrete. Functional rather than writing
    into the caller's buffers: Inductor's scheduler failed on the mutating form in a graph with
    a dynamic sequence (a dependency on a node it had dropped). Without return_lse the LSE is
    empty.
    """
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = _empty_lse(q, return_lse)
    _split_kv_launch(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        AttentionFormat(q_format),
        AttentionFormat(k_format),
        AttentionFormat(v_format),
        AttentionScaleMode(q_scale_mode),
        AttentionScaleMode(k_scale_mode),
        AttentionScaleMode(v_scale_mode),
        softmax_scale,
        AttentionPack(v_pack),
        splits,
        out,
        lse,
    )
    return out, q.new_empty(0, dtype=torch.float32) if lse is None else lse


@_split_kv_op.register_fake
def _split_kv_op_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_descale: Optional[Tensor],  # noqa: UP045
    k_descale: Optional[Tensor],  # noqa: UP045
    v_descale: Optional[Tensor],  # noqa: UP045
    q_format: int,
    k_format: int,
    v_format: int,
    q_scale_mode: int,
    k_scale_mode: int,
    v_scale_mode: int,
    softmax_scale: Optional[float],  # noqa: UP045
    v_pack: int,
    splits: int,
    return_lse: bool,
) -> tuple[Tensor, Tensor]:
    del k, v, q_descale, k_descale, v_descale, splits
    lse = _empty_lse(q, return_lse)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    return out, q.new_empty(0, dtype=torch.float32) if lse is None else lse


def _k_mean(k: Tensor, kind: _RawRecipeKind) -> Optional[Tensor]:  # noqa: UP045
    """A per-(batch, head, channel) constant to remove from K, or None if it would not pay.

    Softmax is shift-invariant in a component shared by every key, but quantization noise is not,
    so once that component dominates, removing it is a large win: measured 3.5x on FP8 and 5.1x on
    MXFP4 at the extreme. Recipes that never quantize K have nothing to gain.

    Shift-invariance holds for *any* constant vector, not just the exact mean, so this estimates it
    from a strided sample. That keeps the cost independent of sequence length -- a full reduction
    over K is what made centering too expensive to keep before -- and a few thousand rows estimate
    the shared component to well under the accuracy it is worth removing.

    It is also not a win at every magnitude. The subtraction takes energy out of K's RMS but not
    out of its outliers, so a per-tensor scale (set by amax) gets relatively coarser. Below a
    common mode of ~0.85 that costs more than the shared component does, and real traces sit at
    0.12-0.76, so the gate leaves them untouched.
    """
    if kind in (_RawRecipeKind.BF16, _RawRecipeKind.BF16_FP8):
        return None
    # CPU operands are rejected after the remaining argument checks; let those run first.
    if not k.is_cuda:
        return None
    return k_smooth_mean(k, _K_SMOOTH_SAMPLE_ROWS, _K_SMOOTH_MIN_COMMON)


def _restore_k_mean_in_lse(
    lse: Optional[Tensor],  # noqa: UP045
    q: Tensor,
    k_mean: Optional[Tensor],  # noqa: UP045
    softmax_scale: Optional[float],  # noqa: UP045
) -> Optional[Tensor]:  # noqa: UP045
    """Undo K smoothing in the exported LSE.

    Smoothing runs the kernel against ``k - k_mean``, which shifts every score in the call by the
    per-query constant ``q @ k_mean``. Output is unaffected because a shift shared by all keys
    cancels in the softmax, but the LSE inherits it. Ring attention weights each chunk by
    ``exp(lse)`` and derives a separate ``k_mean`` per chunk, so leaving the shift in mis-weights
    the chunks against one another.
    """
    if lse is None or k_mean is None:
        return lse
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    # k_mean carries one row per KV head, and under GQA query head j reads KV head j // ratio.
    heads_q, heads_k = q.shape[2], k_mean.shape[1]
    if heads_q != heads_k:
        k_mean = k_mean.repeat_interleave(heads_q // heads_k, dim=1)
    lse += torch.einsum("bshd,bhd->bhs", q, k_mean.to(q.dtype)).float() * scale
    return lse


def _validate_mha_v4_raw_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Optional[Tensor],  # noqa: UP045
    operation: str,
) -> Tensor:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(f"{operation} expects BSHD Q, K, and V tensors")
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        raise ValueError(f"{operation} currently expects BF16 Q, K, and V inputs")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        raise ValueError(f"{operation} requires one head dimension across Q, K, and V")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError(f"{operation} currently requires contiguous BSHD inputs")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError(f"{operation} requires Q, K, and V with the same batch size")
    if k.shape[1] != v.shape[1] or k.shape[2] != v.shape[2]:
        raise ValueError(
            f"{operation} requires K and V with matching sequence and head dimensions"
        )
    _validate_gqa_heads(q.shape[2], k.shape[2], operation)
    if out is None:
        return torch.empty_like(q, dtype=torch.bfloat16)
    if out.shape != q.shape or out.dtype != torch.bfloat16 or out.device != q.device:
        raise ValueError("out must match Q's shape/device and have BF16 dtype")
    return out


_MHA_V4_THD_MAX_SPLITS = 4


def _resolve_thd_kv_splits(
    kv_splits: Union[int, str],  # noqa: UP007
    q: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    causal: bool,
    q_format: AttentionFormat,
    v_format: AttentionFormat,
) -> int:
    """The KV slices a THD launch cuts each work-group's key walk into.

    A causal work-group owns Q tile i and its mirror n - 1 - i, which together walk n + 1 tiles
    of keys; a non-causal one owns one Q tile and walks all n. A slice keeps at least one Q tile
    of that walk.

    Not mha_v4_kv_splits(), whose rule is the dense fold's: this row slices inside the one
    launch, so a count neither has to divide the keys nor costs a copy at any batch. "auto"
    takes the most slices, up to _MHA_V4_THD_MAX_SPLITS, whose work-groups still fit on the CUs
    once, since a second slice on a CU reloads Q: the causal grid is one work-group per
    (document, head, pair of Q tiles), so 6/1 heads at 4K launch 48 on MI355X's 256 CUs. There,
    6/1 causal device time with the merge is 141 -> 83 us at 4K (4 slices) and 258 -> 209 us at
    8K (2). Partials are FP32, so the merged error stays below CK's at any count.
    """
    q_tiles = -(-max_seqlen // _MHA_V4_Q_TILE)
    q_groups, most = ((q_tiles + 1) // 2, q_tiles + 1) if causal else (q_tiles, q_tiles)
    if kv_splits == "auto":
        if _lse_unsupported(q_format, v_format) is not None:
            return 1
        work_groups = (cu_seqlens.numel() - 1) * q.shape[1] * q_groups
        cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        return max(1, min(_MHA_V4_THD_MAX_SPLITS, cus // max(work_groups, 1), most))
    if isinstance(kv_splits, bool) or not isinstance(kv_splits, int) or kv_splits < 1:
        raise ValueError(
            f'kv_splits must be a positive int or "auto", got {kv_splits!r}'
        )
    if kv_splits == 1:
        return 1
    _check_lse_capable(q_format, v_format)
    if kv_splits > most:
        raise ValueError(
            f"kv_splits={kv_splits} must leave every slice at least one {_MHA_V4_Q_TILE}-key "
            f"tile: at most {most} for max_seqlen {max_seqlen}"
            + (" under a causal mask" if causal else "")
        )
    return kv_splits


def _mha_v4_thd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    recipe: _RawRecipePlan,
    q_format: AttentionFormat,
    v_format: AttentionFormat,
    cu_seqlens: Tensor,
    max_seqlen: Optional[int],  # noqa: UP045
    causal: bool,
    softmax_scale: Optional[float],  # noqa: UP045
    out: Optional[Tensor],  # noqa: UP045
    return_lse: bool,
    kv_splits: Union[int, str],  # noqa: UP007
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """mha_v4 over THD operands; see its docstring. The launcher validates the tensors."""
    if recipe.kind != _RawRecipeKind.BF16:
        raise NotImplementedError(
            "mha_v4 with cu_seqlens is implemented for all-BF16 operands only, got "
            f"{q_format.name} Q/K with {v_format.name} V"
        )
    if max_seqlen is None:
        raise ValueError(
            "mha_v4 with cu_seqlens needs max_seqlen, its longest document"
        )
    if q.dim() != 3:
        raise ValueError(
            "mha_v4 with cu_seqlens expects THD [total_tokens, heads, head_dim] Q, K, and V"
        )
    _check_head_dim(q.shape[-1], q_format, v_format, False, "mha_v4", False)
    if return_lse:
        _check_lse_capable(q_format, v_format)
    if out is None:
        out = torch.empty_like(q)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("out must match Q's shape/device and have BF16 dtype")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    max_seqlen = int(max_seqlen)
    splits = _resolve_thd_kv_splits(
        kv_splits, q, cu_seqlens, max_seqlen, causal, q_format, v_format
    )

    # The launcher writes [splits, total, heads, head_dim] and [splits, heads, total]: the answer
    # itself at one slice, and otherwise the FP32 partials lse_merge folds as one batch of
    # `splits`.
    total, heads = q.shape[0], q.shape[1]
    sliced_out = (
        out.unsqueeze(0)
        if splits == 1
        else torch.empty((splits, *q.shape), dtype=torch.float32, device=q.device)
    )
    sliced_lse = (
        torch.empty((splits, heads, total), dtype=torch.float32, device=q.device)
        if return_lse or splits > 1
        else None
    )
    _mha_v4_fwd_thd_launch(
        q,
        k,
        v,
        sliced_out,
        cu_seqlens,
        max_seqlen,
        float(softmax_scale),
        causal,
        splits,
        sliced_lse,
    )
    if splits == 1:
        return (out, sliced_lse[0]) if return_lse else out
    lse = (
        torch.empty((1, heads, total), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    _merge_kv_splits(sliced_out, sliced_lse, out.unsqueeze(0), lse)
    return (out, lse[0]) if return_lse else out


def mha_v4(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    softmax_scale: Optional[float] = None,  # noqa: UP045
    out: Optional[Tensor] = None,  # noqa: UP045
    return_lse: bool = False,
    block_mask: Optional[Tensor] = None,  # noqa: UP045
    q_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    k_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    v_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    seqlens_k: Optional[Tensor] = None,  # noqa: UP045
    kv_splits: Union[int, str] = 1,  # noqa: UP007
    block_tile: Optional[tuple[int, int]] = None,  # noqa: UP045
    cu_seqlens: Optional[Tensor] = None,  # noqa: UP045
    max_seqlen: Optional[int] = None,  # noqa: UP045
    causal: bool = False,
    causal_block: int = 1,
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """Quantize BF16 BSHD operands and run MHA v4.

    Q and K formats must match. Formats select the canonical quantizers and
    scale modes unless all three scale-mode arguments select another supported
    recipe.
    K and V may have fewer heads than Q for GQA. The Q-to-KV head ratio must
    be a power of two no greater than 16; output retains Q's head count.
    ``block_mask`` is optional boolean tile metadata: ``[B, H, Qtiles, KVtiles]``
    or ``[B, Qtiles, KVtiles]`` (broadcast heads). Its geometry is ``block_tile``,
    defaulting to the geometry this call's own operands dispatch at: 256x64 on
    gfx950 for BF16 and BF16/FP8, 256x128 there for everything else, 256x64 on
    gfx942. Both also accept 64x64 for finer routing, gfx942 in FP8, I8/FP8, BF16 and
    BF16/FP8. Ask
    mha_v4_block_tiles() with this call's operands rather than assuming: a
    geometry need not exist in every precision. Sparse LUT rows are one
    per query head; K/V addressing uses the GQA ratio. A row may select nothing:
    an all-False row is a no-op that writes a zero output tile.
    With ``return_lse`` the call returns ``(out, lse)``, where ``lse`` is FP32
    ``[batch, heads, Sq]`` holding ``ln(sum exp(s - max)) + max`` over the scores the
    kernel actually computed, i.e. the QUANTIZED scores. Its error tracks the row max at
    each format's score precision: about 0.001 nats for BF16 Q/K, but 36 (MXFP6) and 153
    (MXFP4) against 1418 nats of range. That is harmless when merging ring-attention
    chunks produced by the SAME recipe, where a chunk whose row max sits far above its
    peers carries an exponentially larger merge weight. Do not use it as an absolute
    quantity (entropy, perplexity) or to merge chunks across DIFFERENT recipes, where the
    per-recipe biases stop cancelling.
    ``kv_splits`` splits the keys into that many ranges, run as extra batches of one launch
    and merged by their LSE, for grids too small to fill the GPU: a short sequence with few
    heads. ``"auto"`` picks the count with mha_v4_kv_splits() and falls back to 1 wherever
    splitting is unsupported. At batch 1 without ``return_lse``, where the whole 256-row query
    tiles cover at least one round of the CUs and a last partial tile would run a round alone, it may
    instead, where the cost model prefers it, run the whole tiles unsplit and only the tail rows
    over key ranges, in a second launch. Operands are quantized once, before the split, so per-tensor
    scales stay global. For BF16, BF16/FP8, INT8/FP8 and FP8/FP8 operands whose dense row
    exports the LSE (every row on gfx942 and gfx950), without ``block_mask`` or ``seqlens_k``.
    The ranges are
    equal when the count divides the key length; otherwise the last one takes the remainder,
    which needs operands that take per-batch key lengths (all four on gfx950), and any others
    need a count that divides it. A count is at most the key length over the KV tile of the
    operands' dense row (64 for BF16 and BF16/FP8 on gfx950, 128 for INT8/FP8 and FP8/FP8), so
    every range holds at least one KV tile.
    ``"auto"`` minimizes device time, so it is meant for HIP-graph-replayed or torch.compile'd
    callers. A split adds ~35 us of host time per eager call (more with a remainder), mostly the
    merge's Triton launch, and at the short sequences it targets an eager call is already bound
    by host time: BF16/FP8 on MI355X at [1, 4352, 3, 128] took 40 us replayed at 4 splits
    against 61 us unsplit, but 105 us eager against 66 us.
    ``cu_seqlens`` switches the operands to THD: whole documents concatenated along the token
    axis, Q ``[total, Hq, D]`` and K/V ``[total, Hkv, D]`` for any ``Hq % Hkv == 0``, delimited
    for Q and K alike by int32 ``cu_seqlens`` ``[batch + 1]``, with ``max_seqlen`` the longest
    document. ``causal`` then keeps each query to its document's keys up to its own row. For
    all-BF16 operands at head dimension 256 on gfx950, without ``block_mask`` or ``seqlens_k``.
    ``out`` is shaped like Q and the LSE is ``[Hq, total]``. Token offsets are 64-bit, so a pack
    may exceed 4 GiB. ``kv_splits`` here slices each work-group's key walk inside the one launch,
    so a count has nothing to divide: a slice keeps at least 256 keys of the longest document's
    walk, and the per-slice outputs hold a split pack's output under 4 GiB. ``"auto"`` takes the
    most slices that still fit the grid on the CUs once.
    ``causal`` on BSHD operands masks from the bottom right, as flash-attn does: the queries are
    the last Sq positions of the keys, so query i stands at key position p = i + Sk - Sq and sees
    keys [0, p]. ``causal_block`` widens that to whole blocks of that many tokens, keys
    [0, (p // causal_block + 1) * causal_block): a query sees all of its own block, as
    block-wise (chunked) causal models need. With ``seqlens_k``, Sk is each batch's own length.
    A query before the first key sees nothing: its output is 0 and its LSE -inf. For MXFP4,
    MXFP6 and MXFP8 operands at head dimension 256, and MXFP4, MXFP6, MXFP8, FP8 and INT8/FP8
    at head dimension 128, on gfx950, without ``block_mask``.
    ``kv_splits`` here cuts each work-group's key walk into slices inside the one launch, as in
    THD, and a slice keeps at least one KV tile of the longest walk.
    """
    if cu_seqlens is not None:
        if block_mask is not None or seqlens_k is not None:
            raise NotImplementedError(
                "mha_v4 with cu_seqlens attends over whole documents; it does not combine "
                "with block_mask or seqlens_k"
            )
        if causal_block != 1:
            raise NotImplementedError(
                "mha_v4 with cu_seqlens masks per token; causal_block needs BSHD operands"
            )
        return _mha_v4_thd(
            q,
            k,
            v,
            _resolve_raw_recipe(
                q_format,
                k_format,
                v_format,
                q_scale_mode,
                k_scale_mode,
                v_scale_mode,
                sparse=False,
            ),
            q_format,
            v_format,
            cu_seqlens,
            max_seqlen,
            causal,
            softmax_scale,
            out,
            return_lse,
            kv_splits,
        )
    if causal and block_mask is not None:
        raise NotImplementedError("causal mha_v4 does not combine with block_mask yet")
    if not causal and causal_block != 1:
        raise ValueError("causal_block sizes the causal mask; pass causal=True")
    if max_seqlen is not None:
        raise ValueError("max_seqlen is cu_seqlens' longest document; pass both")
    if return_lse:
        _check_lse_capable(q_format, v_format)
    # Checked before quantization so the MX paths fail here, not inside their own launcher.
    if seqlens_k is not None:
        if block_mask is not None:
            raise NotImplementedError(
                "sorted-sparse MHA v4 does not accept per-batch key lengths yet"
            )
        _check_key_lengths_capable(q_format, v_format)
    out_given = out is not None
    out = _validate_mha_v4_raw_inputs(q, k, v, out, "mha_v4")
    sparse = block_mask is not None
    recipe = _resolve_raw_recipe(
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        sparse=sparse,
    )
    _check_head_dim(
        q.shape[-1],
        q_format,
        v_format,
        sparse,
        "mha_v4",
        recipe.kind == _RawRecipeKind.MXFP8,
    )
    q_scale_mode, k_scale_mode, v_scale_mode = recipe.scale_modes
    # A causal row slices the keys inside its launch, so the count goes to the launcher, which
    # picks an "auto" one itself, and nothing is folded into the batch here.
    slices = 1
    if causal:
        _causal_kv_tile(
            q_format,
            k_format,
            v_format,
            recipe.scale_modes,
            recipe.v_pack,
            q.shape[-1],
            causal_block,
            kv_splits,
            zero_means_auto=False,
        )
        slices = _KV_SPLITS_AT_LAUNCH if kv_splits == "auto" else kv_splits
        kv_splits = 1
    causal_launch = (causal_block if causal else 0, slices)
    splits = _resolve_kv_splits(
        kv_splits,
        recipe,
        q_format,
        k_format,
        v_format,
        q,
        k,
        sparse,
        seqlens_k is not None,
        return_lse,
    )

    # Every quantized K path fuses the subtraction into its rotation kernel, except INT8, whose
    # quantizer is still Triton and so needs a materialised K.
    k_mean = _k_mean(k, recipe.kind)
    # INT8 materialises the subtraction below and drops k_mean, so keep it for the LSE correction.
    k_mean_lse = k_mean
    if k_mean is not None and recipe.kind is _RawRecipeKind.INT8_FP8:
        k = (k.float() - k_mean.unsqueeze(1)).to(k.dtype)
        k_mean = None

    lut_indices: Optional[Tensor] = None  # noqa: UP045
    lut_start: Optional[Tensor] = None  # noqa: UP045
    lut_count: Optional[Tensor] = None  # noqa: UP045
    if block_mask is not None:
        operands = mha_v4_operands(
            q_format,
            k_format,
            v_format,
            q_scale_mode,
            k_scale_mode,
            v_scale_mode,
            recipe.v_pack,
        )
        # This recipe's own geometry, not the arch's: the rows do not agree on the KV tile at a
        # given Q tile, so the mask has to be cut to the tile these operands dispatch at.
        if block_tile is None:
            block_tile = mha_v4_block_tile(operands, MHA_V4_SPARSE_MODE)
        _check_block_tile(
            q_format, k_format, v_format, operands, MHA_V4_SPARSE_MODE, block_tile
        )
        lut_indices, lut_start, lut_count = _block_mask_to_lut(
            block_mask, q, k, block_tile
        )
    packed_lut = {
        "kv_block_indices": lut_indices,
        "lut_start": lut_start,
        "lut_count": lut_count,
        "block_tile": block_tile,
    }
    # Set by the two recipes that reach the kernel through their own custom op instead of calling
    # mha_v4_packed directly; the shared tail below runs it.
    launch = None
    if recipe.kind == _RawRecipeKind.BF16:
        q_quantized, q_descale = q, q
        k_quantized, k_descale = k, k
        v_quantized, v_descale = v, v
    elif recipe.kind == _RawRecipeKind.BF16_FP8:
        q_quantized, q_descale = q, q
        k_quantized, k_descale = k, k
        v_quantized, v_descale = quantize_fp8(v)
    elif recipe.kind == _RawRecipeKind.MXFP8:
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        multiplier = mha_v4_q_multiplier(softmax_scale)
        v_quantized, v_descale = quantize_fp8(v)
        if q.shape[-1] == MHA_V4_HD256:
            q_quantized, q_descale = quantize_mxfp8_q_hd256(q, multiplier)
            k_records, k_descale = quantize_mxfp8_k_hd256(k, k_mean)
            launch = functools.partial(
                _launch_mxfp8_hd256,
                q_quantized,
                q_descale,
                k_records,
                k_descale,
                v_quantized,
                v_descale,
                out,
                k.shape[1],
                k.shape[2],
                softmax_scale,
                seqlens_k,
            )
        else:
            q_quantized, q_descale = quantize_mxfp8_q(q, multiplier)
            k_quantized, k_descale = quantize_mxfp8_k(k, k_mean)
    elif recipe.kind == _RawRecipeKind.INT8_FP8:
        q_quantized, q_descale = quantize_int8(q)
        k_quantized, k_descale = quantize_int8(k)
        v_quantized, v_descale = quantize_fp8(v)
    elif recipe.kind == _RawRecipeKind.FP8:
        q_quantized, q_descale = quantize_fp8_rotated(q)
        k_quantized, k_descale = quantize_fp8_rotated(k, k_mean)
        if _is_fp8_format(v_format):
            v_quantized, v_descale = quantize_fp8(v)
        elif recipe.v_pack == AttentionPack.V_FOR_FP6_P:
            v_quantized, v_descale = quantize_v_mxfp6_fp6_p(v)
        else:
            v_quantized, v_descale = quantize_v_mxfp6(v)
    elif recipe.kind == _RawRecipeKind.MXFP4:
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        quant_q, quant_k, quant_v = mha_v4_mx_producers(
            AttentionFormat.MXFP4, q.shape[-1]
        )
        q_quantized, q_descale = quant_q(q, mha_v4_q_multiplier(softmax_scale))
        k_quantized, k_descale = quant_k(k, k_mean)
        v_quantized, v_descale = quant_v(v)
        if lut_indices is None:
            launch = functools.partial(
                _launch_mxfp4_coalesced,
                q_quantized,
                q_descale,
                k_quantized,
                k_descale,
                v_quantized,
                v_descale,
                out,
                int(v_format),
                int(recipe.v_pack),
                softmax_scale,
                seqlens_k,
            )
        else:
            k_view = mxfp4_k_view(k_quantized, k_descale)
            v_view = mxfp4_v_view(v_quantized, v_descale, k.shape[1])
            k_quantized = k_view
            v_quantized = v_view
    elif recipe.kind == _RawRecipeKind.MXFP6:
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        quant_q, quant_k, quant_v = mha_v4_mx_producers(
            AttentionFormat.MXFP6, q.shape[-1]
        )
        q_quantized, q_descale = quant_q(q, mha_v4_q_multiplier(softmax_scale))
        k_quantized, k_descale = quant_k(k, k_mean)
        if _is_fp8_format(v_format):
            v_quantized, v_descale = quantize_v_fp8(v)
        elif v_format == AttentionFormat.MXFP6:
            v_quantized, v_descale = quant_v(v)
        else:
            v_quantized, v_descale = quantize_v_mxfp4_fp6_p(v)
        if lut_indices is None:
            launch = functools.partial(
                _launch_mxfp6,
                q_quantized,
                q_descale,
                k_quantized,
                k_descale,
                v_quantized,
                v_descale,
                out,
                k.shape[1],
                k.shape[2],
                int(v_format),
                int(recipe.v_pack),
                softmax_scale,
                seqlens_k,
            )
        else:
            k_view, k_descale_view = mxfp6_k_view(
                k_quantized, k_descale, q.shape[0], k.shape[1], k.shape[2]
            )
            v_view = (
                v_quantized
                if v_format != AttentionFormat.MXFP4
                else mxfp4_v_view(v_quantized, v_descale, k.shape[1])
            )
            k_quantized = k_view
            k_descale = k_descale_view
            v_quantized = v_view
    else:
        raise AssertionError(f"unhandled MHA v4 raw recipe: {recipe.kind!r}")

    if launch is not None:
        lse_out = _empty_lse(q, return_lse)
        launch(lse_out, *causal_launch)
        if return_lse:
            return out, _restore_k_mean_in_lse(lse_out, q, k_mean_lse, softmax_scale)
        return out

    if splits != 1:
        split_operands = (
            q_quantized,
            k_quantized,
            v_quantized,
            None if q_descale is q_quantized else q_descale,
            None if k_descale is k_quantized else k_descale,
            None if v_descale is v_quantized else v_descale,
        )
        if torch.compiler.is_compiling():
            split_out, lse_out = _split_kv_op(
                *split_operands,
                int(q_format),
                int(k_format),
                int(v_format),
                int(q_scale_mode),
                int(k_scale_mode),
                int(v_scale_mode),
                softmax_scale,
                int(recipe.v_pack),
                splits,
                return_lse,
            )
            if out_given:
                out.copy_(split_out)
            else:
                out = split_out
        else:
            lse_out = _empty_lse(q, return_lse)
            _split_kv_launch(
                *split_operands,
                q_format,
                k_format,
                v_format,
                q_scale_mode,
                k_scale_mode,
                v_scale_mode,
                softmax_scale,
                recipe.v_pack,
                splits,
                out,
                lse_out,
            )
        if return_lse:
            return out, _restore_k_mean_in_lse(lse_out, q, k_mean_lse, softmax_scale)
        return out

    result = mha_v4_packed(
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale=softmax_scale,
        out=out,
        return_lse=return_lse,
        v_pack=recipe.v_pack,
        seqlens_k=seqlens_k,
        causal=causal,
        causal_block=causal_block,
        kv_splits=slices,
        **packed_lut,
    )
    if return_lse:
        packed_out, packed_lse = result
        return packed_out, _restore_k_mean_in_lse(
            packed_lse, q, k_mean_lse, softmax_scale
        )
    return result


def mha_v4_sol(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_format: AttentionFormat,
    k_format: AttentionFormat,
    v_format: AttentionFormat,
    beta: float = 0.4,
    softmax_scale: Optional[float] = None,  # noqa: UP045
    out: Optional[Tensor] = None,  # noqa: UP045
    return_lse: bool = False,
    block_tile: Optional[tuple[int, int]] = None,  # noqa: UP045
    kv_range_tokens: int = 0,
    sorted_dispatch: Optional[bool] = None,  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """Quantize BF16 BSHD operands, route the blocks, and run non-causal Sol-Attn MHA v4.

    Sol-Attn (arXiv 2607.24027) computes the above-threshold KV blocks exactly and recovers the
    rest from pooled per-block K/V under the same online softmax, so dropping a block costs its
    higher-order terms rather than all of its mass. ``beta`` sets the threshold at
    ``mean_j(proxy) + beta * std_j(proxy)`` per query tile, so it selects a block *density* rather
    than a block count: larger beta keeps fewer blocks exact and leans harder on the correction.

    Unlike ``mha_v4(block_mask=...)`` the selection is not the caller's to pass, because routing
    has to see the quantized K that the kernel will read. Everything here is traceable, so this
    composes under torch.compile(fullgraph=True).

    Only recipes with a mode-2 manifest row are supported. The per-tensor and BF16 ones pool K/V in
    the source dtype and reuse the source descales. Every recipe with an MX V (MXFP4, MXFP6, f8f6,
    f6f4) runs the FP6-P rows. An MX operand's codes are not element addressable, so it is pooled
    from its BF16 input and quantized again with pooled scales of its own, and an MX Q/K routes on
    those BF16 means, which the packers' shared Q/K rotation leaves unchanged. f8f6's FP8 Q/K
    routes and pools on its codes, as the per-tensor recipes do, and so does f6f8's FP8 V, whose
    per-channel descale survives pooling. MXFP8 shares FP8's formats and so is not reachable here;
    it runs through mha_v4_packed.

    K is smoothed as in mha_v4(): a component shared by every key is removed before quantization
    when it dominates K. That shift cancels in the exact and pooled columns alike and does not move
    the routing threshold; only the LSE carries it, and it is added back there.

    ``block_tile`` sets the routing and dispatch geometry, defaulting to the geometry this call's
    own operands dispatch at. A finer tile raises beta's resolution -- the threshold is per query
    tile, so a smaller block has less mass to hide behind -- at the cost of more work per token.
    BF16 and BF16/FP8 route on a 64-token block by default; FP8, BF16 and BF16/FP8 also have a
    64x64 row, which narrows the query tile too. Routing, pooling and the kernel all read it from
    here, so they cannot end up disagreeing.

    ``return_lse`` gives the log-sum-exp of the ONE softmax the exact and pooled branches share,
    so it counts the proxy columns too. That merges exactly: a ring merge adds numerators and
    denominators separately, and the proxy sits in both, so the cancellation that makes the
    single-rank output good survives the merge unchanged (measured to 1.6e-7 in fp32 against a
    single-rank run of the same problem).

    What does NOT survive a shard is the routing. The threshold above is taken over the blocks
    this call is shown, so a rank holding part of the KV normalizes against its own shard, and the
    merged result is Sol-Attn with a selection that depends on how the keys were split. Usually
    that is harmless or even generous -- a homogeneous shard clears the bar more often, costing
    exact work rather than accuracy -- but a rank whose blocks are uniformly relevant has almost no
    spread for beta to cut against, so it pools content it holds: a constructed case measured 0.68
    against exact attention on one rank and 0.50 split across two. Decide the routing globally if
    that matters; ``mha_v4(block_mask=...)`` takes a selection the caller owns.

    ``kv_range_tokens`` splits the softmax, not the routing: the kernel restarts its max and pooled
    correction every that many keys and merges the ranges by LSE, while the selection above stays
    global. See mha_v4_packed for the constraints; 0 is one range.

    ``sorted_dispatch`` starts the query tiles with the most exact blocks first; see
    mha_v4_packed. It changes only the order, never the output.
    """
    is_fp8_recipe = (
        q_format in _FP8_FORMATS and k_format == q_format and v_format == q_format
    )
    is_i8fp8_recipe = (
        q_format == AttentionFormat.INT8
        and k_format == q_format
        and _is_fp8_format(v_format)
    )
    is_bf16_qk_recipe = q_format == AttentionFormat.BF16 and k_format == q_format
    # The rows with an MX operand: the FP6-P ones (MXFP4, MXFP6, f8f6 and f6f4) and f6f8.
    is_mx_recipe = k_format == q_format and (
        (q_format, v_format)
        in (
            (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
            (AttentionFormat.MXFP6, AttentionFormat.MXFP6),
            (AttentionFormat.FP8, AttentionFormat.MXFP6),
            (AttentionFormat.MXFP6, AttentionFormat.MXFP4),
        )
        or (q_format == AttentionFormat.MXFP6 and _is_fp8_format(v_format))
    )
    if not (is_fp8_recipe or is_i8fp8_recipe or is_bf16_qk_recipe or is_mx_recipe):
        raise NotImplementedError(
            "Sol-Attn MHA v4 currently has manifest rows for the per-tensor FP8, i8fp8, bf16, "
            "bf16fp8, MXFP4, MXFP6, f8f6, f6f4 and f6f8 recipes only; got "
            f"Q={q_format.name}, K={k_format.name}, V={v_format.name}"
        )
    if return_lse:
        _check_lse_capable(q_format, v_format)
    out = _validate_mha_v4_raw_inputs(q, k, v, out, "mha_v4_sol")
    recipe = _resolve_raw_recipe(
        q_format, k_format, v_format, None, None, None, sparse=True
    )
    q_scale_mode, k_scale_mode, v_scale_mode = recipe.scale_modes
    v_pack = recipe.v_pack
    operands = mha_v4_operands(
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack,
    )
    tile_m, tile_n = (
        mha_v4_block_tile(operands, MHA_V4_SOL_MODE)
        if block_tile is None
        else block_tile
    )
    _check_block_tile(
        q_format, k_format, v_format, operands, MHA_V4_SOL_MODE, (tile_m, tile_n)
    )

    # K smoothing as in mha_v4(). The shift moves every score of a query row by the same q @ k_mean,
    # pooled columns included, since a block mean of k - k_mean is the block mean minus k_mean; and
    # it moves every block's routing proxy for a query tile by one constant, which leaves the
    # mean + beta * std threshold selecting the same blocks. Only the LSE keeps it.
    k_mean = _k_mean(k, recipe.kind)
    if is_mx_recipe:
        return _with_k_mean_in_lse(
            _mha_v4_sol_mx(
                q,
                k,
                v,
                q_format,
                v_format,
                beta,
                softmax_scale,
                out,
                return_lse,
                (tile_m, tile_n),
                kv_range_tokens,
                sorted_dispatch,
                k_mean,
            ),
            return_lse,
            q,
            k_mean,
            softmax_scale,
        )
    if is_bf16_qk_recipe:
        # Nothing to quantize on the Q/K side, so the descales are placeholders the NONE scale
        # mode makes the kernel ignore, exactly as in mha_v4().
        q_quantized, q_descale = q, q
        k_quantized, k_descale = k, k
    elif is_i8fp8_recipe:
        # INT8's quantizer takes no mean, so the subtraction is materialised, as in mha_v4().
        q_quantized, q_descale = quantize_int8(q)
        k_quantized, k_descale = quantize_int8(
            (k.float() - k_mean.unsqueeze(1)).to(k.dtype)
        )
    else:
        q_quantized, q_descale = quantize_fp8_rotated(q)
        k_quantized, k_descale = quantize_fp8_rotated(k, k_mean)
    v_quantized, v_descale = quantize_fp8(v) if _is_fp8_format(v_format) else (v, v)

    # Routed from the quantized K/V, not the BF16 inputs: the proxy scores have to be the ones the
    # kernel's exact pass will reproduce, or a block sitting within rounding distance of the
    # threshold can be selected here and skipped there.
    plan = sol_prepare(
        q_quantized,
        k_quantized,
        v_quantized,
        beta=beta,
        BLOCK_M=tile_m,
        BLOCK_N=tile_n,
        num_heads=q.shape[2],
    )

    result = mha_v4_packed(
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        q_format,
        k_format,
        v_format,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        softmax_scale=softmax_scale,
        out=out,
        return_lse=return_lse,
        kv_block_indices=plan["kv_block_indices"],
        lut_start=plan["lut_start"],
        lut_count=plan["lut_count"],
        mean_k=plan["mean_k"],
        mean_v=plan["mean_v"],
        block_bitmap=plan["block_bitmap"],
        block_tile=(tile_m, tile_n),
        kv_range_tokens=kv_range_tokens,
        sorted_dispatch=sorted_dispatch,
    )
    return _with_k_mean_in_lse(result, return_lse, q, k_mean, softmax_scale)


def _with_k_mean_in_lse(
    result: Union[Tensor, tuple[Tensor, Tensor]],  # noqa: UP007
    return_lse: bool,
    q: Tensor,
    k_mean: Optional[Tensor],  # noqa: UP045
    softmax_scale: Optional[float],  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    if not return_lse:
        return result
    out, lse = result
    return out, _restore_k_mean_in_lse(lse, q, k_mean, softmax_scale)


def _mha_v4_sol_mx(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    qk_format: AttentionFormat,
    v_format: AttentionFormat,
    beta: float,
    softmax_scale: Optional[float],  # noqa: UP045
    out: Tensor,
    return_lse: bool,
    block_tile: tuple[int, int],
    kv_range_tokens: int,
    sorted_dispatch: Optional[bool],  # noqa: UP045
    k_mean: Optional[Tensor],  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """mha_v4_sol for a recipe with an MX operand: the FP6-P rows, and f6f8.

    A packed MX Q/K routes on the BF16 Q and pools K from its source; an FP8 Q/K is addressable,
    so it routes and pools on the stored codes as the per-tensor recipes do. An MX V is packed
    FP6-P and pools from its source; f6f8's FP8 V is addressable and pools on its codes.

    k_mean is the K smoothing shift, which every K quantizer here subtracts. Stored codes carry it
    already; a packed K pools from its unshifted source, so sol_prepare takes it as k_shift. The
    returned LSE still holds the shift, for the caller to restore.
    """
    if softmax_scale is None:
        softmax_scale = 128**-0.5
    multiplier = mha_v4_q_multiplier(softmax_scale)
    if qk_format == AttentionFormat.MXFP4:
        q_quantized, q_descale = quantize_mxfp4_q(q, multiplier)
        k_raw, k_descale = quantize_mxfp4_k(k, k_mean)
        k_quantized = mxfp4_k_view(k_raw, k_descale)
        q_routing, k_source, k_packed_format = q, k, "mxfp4"
    elif qk_format == AttentionFormat.MXFP6:
        q_quantized, q_descale = quantize_mxfp6_q(q, multiplier)
        k_raw, k_descale_raw = quantize_mxfp6_k(k, k_mean)
        k_quantized, k_descale = mxfp6_k_view(
            k_raw, k_descale_raw, k.shape[0], k.shape[1], k.shape[2]
        )
        q_routing, k_source, k_packed_format = q, k, "mxfp6"
    else:
        q_quantized, q_descale = quantize_fp8_rotated(q)
        k_quantized, k_descale = quantize_fp8_rotated(k, k_mean)
        q_routing, k_source, k_packed_format = q_quantized, None, None
    v_pack = AttentionPack.V_FOR_FP6_P
    if v_format == AttentionFormat.MXFP4:
        v_raw, v_descale = quantize_v_mxfp4_fp6_p(v)
        v_quantized = mxfp4_v_view(v_raw, v_descale, k.shape[1])
        v_packed_format = "mxfp4_fp6_p"
    elif _is_fp8_format(v_format):
        v_quantized, v_descale = quantize_v_fp8(v)
        v_packed_format, v_pack = None, AttentionPack.DEFAULT
    else:
        v_quantized, v_descale = quantize_v_mxfp6_fp6_p(v)
        v_packed_format = "mxfp6_fp6_p"
    tile_m, tile_n = block_tile
    plan = sol_prepare(
        q_routing,
        k_quantized,
        v_quantized,
        beta=beta,
        BLOCK_M=tile_m,
        BLOCK_N=tile_n,
        num_heads=q.shape[2],
        k_source=k_source,
        v_source=v if v_packed_format is not None else None,
        k_packed_format=k_packed_format,
        v_packed_format=v_packed_format,
        k_shift=k_mean if k_packed_format is not None else None,
    )
    return mha_v4_packed(
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        qk_format,
        qk_format,
        v_format,
        *scale_modes_for_formats(qk_format, qk_format, v_format),
        softmax_scale=softmax_scale,
        out=out,
        return_lse=return_lse,
        kv_block_indices=plan["kv_block_indices"],
        lut_start=plan["lut_start"],
        lut_count=plan["lut_count"],
        mean_k=plan["mean_k"],
        mean_v=plan["mean_v"],
        block_bitmap=plan["block_bitmap"],
        mean_k_scale=plan["mean_k_scale"],
        mean_v_scale=plan["mean_v_scale"],
        block_tile=block_tile,
        kv_range_tokens=kv_range_tokens,
        sorted_dispatch=sorted_dispatch,
        v_pack=v_pack,
    )


def mha_v4_sol3(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta1: float = 1.9,
    beta2: float = 0.0,
    beta3: float = 1.125,
    softmax_scale: Optional[float] = None,  # noqa: UP045
    out: Optional[Tensor] = None,  # noqa: UP045
    return_lse: bool = False,
    force_block_mask: Optional[Tensor] = None,  # noqa: UP045
    token_capacity: Optional[int] = None,  # noqa: UP045
    sorted_dispatch: Optional[bool] = None,  # noqa: UP045
    qkv_format: AttentionFormat = AttentionFormat.BF16,
    local_band: bool = True,
    q_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    k_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    v_scale_mode: Optional[AttentionScaleMode] = None,  # noqa: UP045
    v_format: Optional[AttentionFormat] = None,  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """Route BF16 BSHD operands with Sol^3 and run non-causal Sol^3 MHA v4 (mode 4).

    Sol^3 routes each query tile in three levels. The blocks above ``beta1`` and the blocks near
    the diagonal are computed exactly (Full). Of the rest, the blocks whose estimated softmax
    mass is below the row's mean plus ``beta2`` standard deviations are pooled (Pure). Inside the
    other blocks (Mixed), the keys scoring above the mean plus ``beta3`` standard deviations of
    the row's Mixed keys are computed exactly, and the remaining keys of every non-Full block
    contribute through that block's pooled key and value, weighted by their number. See
    aiter.ops.triton.attention.sol3_route.sol3_prepare for the routing and its arguments.

    Compared with mha_v4_sol at equal exact density, the token level spends the exact budget on
    individual keys, so the error is lower for the same work. Routing reads Q, K and V, and every
    shape it makes depends only on the input shapes, so this composes under
    torch.compile(fullgraph=True).

    ``qkv_format`` is BF16, FP8, MXFP6 or MXFP4, and the three scale modes select another recipe
    of it as in mha_v4(): FP8 with E8M0_PER_1X32 Q and K and an F32_PER_TENSOR V is MXFP8. The
    quantized recipes quantize Q, K and V as mha_v4 does and route on the BF16 operands at their
    rows' 128-key blocks. FP8's pooled K and V are the block means under K's rotation and
    smoothing shift and K's and V's own scales; MXFP8's pooled K takes E8M0 scales of its own, as
    its K does, and its pooled V V's scale. The MXFP6 and MXFP4 token passes read V from an FP8
    copy with one power-of-two scale per channel (quantize_v_fp8_e8m0), since packed MX V cannot
    be gathered by key.

    ``v_format``, when given, is V's format where it differs from Q's and K's: FP8 under a BF16
    ``qkv_format`` is BF16/FP8, and under INT8 it is i8fp8. Both quantize V per tensor and pool
    it under V's scale; i8fp8's Q and K are quantized per tensor as mha_v4_sol does, K less its
    smoothing shift, and its pooled K takes K's shift and scale.

    ``force_block_mask`` (bool, broadcastable to (batch, heads, query tiles, KV blocks)) names
    blocks to compute exactly whatever the routing selects, for example a frozen selection or a
    minority modality. ``token_capacity`` bounds the selected keys over the whole call; a work
    item past it computes its Mixed blocks that have a selected key exactly instead.
    ``local_band=False`` drops the rule that the blocks near each query tile's diagonal are Full,
    for attention whose queries and keys are not aligned. ``return_lse`` and ``sorted_dispatch``
    are as in mha_v4_sol.
    """
    out = _validate_mha_v4_raw_inputs(q, k, v, out, "mha_v4_sol3")
    fmt = AttentionFormat(qkv_format)
    v_fmt = fmt if v_format is None else AttentionFormat(v_format)
    if (fmt, v_fmt) not in _SOL3_FORMATS:
        raise NotImplementedError(
            "Sol^3 MHA v4 has BF16, BF16/FP8, FP8, i8fp8, MXFP8, MXFP6 and MXFP4 rows only; "
            f"got Q/K={fmt.name}, V={v_fmt.name}"
        )
    if return_lse:
        _check_lse_capable(fmt, v_fmt)
    recipe = _resolve_raw_recipe(
        fmt, fmt, v_fmt, q_scale_mode, k_scale_mode, v_scale_mode, sparse=True
    )
    q_scale_mode, k_scale_mode, v_scale_mode = recipe.scale_modes
    operands = mha_v4_operands(
        fmt, fmt, v_fmt, q_scale_mode, k_scale_mode, v_scale_mode, recipe.v_pack
    )
    block_tile = mha_v4_block_tile(operands, MHA_V4_SOL3_MODE)
    _check_block_tile(fmt, fmt, v_fmt, operands, MHA_V4_SOL3_MODE, block_tile)
    plan = sol3_prepare(
        q,
        k,
        v,
        beta1,
        beta2,
        beta3,
        softmax_scale=softmax_scale,
        BLOCK_M=block_tile[0],
        BLOCK_N=block_tile[1],
        force_block_mask=force_block_mask,
        token_capacity=token_capacity,
        local_band=local_band,
        v_absmax=fmt in (AttentionFormat.MXFP6, AttentionFormat.MXFP4),
    )
    if recipe.kind in _SOL3_PER_TENSOR_V_INPUTS:
        k_mean = _k_mean(k, recipe.kind)
        args, kwargs = _SOL3_PER_TENSOR_V_INPUTS[recipe.kind](q, k, v, plan, k_mean)
        return _with_k_mean_in_lse(
            mha_v4_packed(
                *args,
                *recipe.scale_modes,
                v_pack=recipe.v_pack,
                softmax_scale=softmax_scale,
                out=out,
                return_lse=return_lse,
                block_tile=block_tile,
                sorted_dispatch=sorted_dispatch,
                **kwargs,
            ),
            return_lse,
            q,
            k_mean,
            softmax_scale,
        )
    if recipe.kind in (
        _RawRecipeKind.MXFP8,
        _RawRecipeKind.MXFP6,
        _RawRecipeKind.MXFP4,
    ):
        k_mean = _k_mean(k, recipe.kind)
        return _with_k_mean_in_lse(
            _mha_v4_sol3_mx(
                q,
                k,
                v,
                plan,
                k_mean,
                recipe,
                softmax_scale,
                out,
                return_lse,
                block_tile,
                sorted_dispatch,
            ),
            return_lse,
            q,
            k_mean,
            softmax_scale,
        )
    # Nothing to quantize, so the descales are placeholders the NONE scale mode ignores.
    bf16 = AttentionFormat.BF16
    return mha_v4_packed(
        q,
        k,
        v,
        q,
        k,
        v,
        bf16,
        bf16,
        bf16,
        q_scale_mode,
        k_scale_mode,
        v_scale_mode,
        v_pack=recipe.v_pack,
        softmax_scale=softmax_scale,
        out=out,
        return_lse=return_lse,
        kv_block_indices=plan["kv_block_indices"],
        lut_start=plan["lut_start"],
        lut_count=plan["lut_count"],
        mean_k=plan["mean_k"],
        mean_v=plan["mean_v"],
        block_tile=block_tile,
        sorted_dispatch=sorted_dispatch,
        block_remaining=plan["block_remaining"],
        token_ids=plan["token_ids"],
        token_start=plan["token_start"],
        token_count=plan["token_count"],
    )


def _mha_v4_sol3_mx(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
    recipe: _RawRecipePlan,
    softmax_scale: Optional[float],  # noqa: UP045
    out: Tensor,
    return_lse: bool,
    block_tile: tuple[int, int],
    sorted_dispatch: Optional[bool],  # noqa: UP045
) -> Union[Tensor, tuple[Tensor, Tensor]]:  # noqa: UP007
    """mha_v4_sol3's MXFP8, MXFP6 or MXFP4 row, given the BF16 routing plan. The returned LSE
    still holds K's smoothing shift."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    inputs = {
        _RawRecipeKind.MXFP8: _sol3_mxfp8_inputs,
        _RawRecipeKind.MXFP6: _sol3_mxfp6_inputs,
        _RawRecipeKind.MXFP4: _sol3_mxfp4_inputs,
    }[recipe.kind]
    args, kwargs = inputs(q, k, v, plan, k_mean, softmax_scale, block_tile[1])
    return mha_v4_packed(
        *args,
        *recipe.scale_modes,
        v_pack=recipe.v_pack,
        softmax_scale=softmax_scale,
        out=out,
        return_lse=return_lse,
        block_tile=block_tile,
        sorted_dispatch=sorted_dispatch,
        **kwargs,
    )


def _sol3_fp8_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
) -> tuple[tuple, dict]:
    """The quantized operands of an FP8 Sol^3 launch, split as _sol3_mxfp6_inputs splits them.

    Q and K are rotated and quantized per tensor as mha_v4_sol does, K less its smoothing shift,
    and V is quantized per tensor. The kernel descales the pooled columns with the exact ones'
    scales, so the plan's block means take K's rotation and shift and K's and V's scales.
    """
    q_quantized, q_descale = quantize_fp8_rotated(q)
    k_quantized, k_descale = quantize_fp8_rotated(k, k_mean)
    v_quantized, v_descale = quantize_fp8(v)
    mean_k = quantize_fp8_under_scale(
        plan["mean_k"], k_descale, rotate=True, mean=k_mean
    )
    mean_v = quantize_fp8_under_scale(plan["mean_v"], v_descale)
    fp8 = native_fp8_format()
    args = (
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        fp8,
        fp8,
        fp8,
    )
    return args, _sol3_plan_kwargs(plan, mean_k, mean_v)


def _sol3_bf16fp8_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
) -> tuple[tuple, dict]:
    """The operands of a BF16/FP8 Sol^3 launch. Q and K stay BF16, with placeholder descales the
    NONE scale mode ignores, so only V and its block means are quantized, under V's scale.
    """
    v_quantized, v_descale = quantize_fp8(v)
    mean_v = quantize_fp8_under_scale(plan["mean_v"], v_descale)
    bf16 = AttentionFormat.BF16
    args = (
        q,
        k,
        v_quantized,
        q,
        k,
        v_descale,
        bf16,
        bf16,
        native_fp8_format(),
    )
    return args, _sol3_plan_kwargs(plan, plan["mean_k"], mean_v)


def _sol3_i8fp8_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
) -> tuple[tuple, dict]:
    """The quantized operands of an i8fp8 Sol^3 launch: Q and K quantized per tensor to INT8 as
    mha_v4_sol does, K less its smoothing shift, and V per tensor to FP8. The plan's block means
    take K's shift and K's and V's scales."""
    mean_k = plan["mean_k"]
    if k_mean is not None:
        # INT8's quantizer takes no mean, so the subtraction is materialised, as in mha_v4().
        k = (k.float() - k_mean.unsqueeze(1)).to(k.dtype)
        mean_k = (mean_k.float() - k_mean.unsqueeze(1)).to(mean_k.dtype)
    q_quantized, q_descale = quantize_int8(q)
    k_quantized, k_descale = quantize_int8(k)
    v_quantized, v_descale = quantize_fp8(v)
    mean_k = quantize_int8_under_scale(mean_k, k_descale)
    mean_v = quantize_fp8_under_scale(plan["mean_v"], v_descale)
    int8 = AttentionFormat.INT8
    args = (
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        int8,
        int8,
        native_fp8_format(),
    )
    return args, _sol3_plan_kwargs(plan, mean_k, mean_v)


def _sol3_plan_kwargs(plan: dict, mean_k: Tensor, mean_v: Tensor) -> dict:
    return {
        "kv_block_indices": plan["kv_block_indices"],
        "lut_start": plan["lut_start"],
        "lut_count": plan["lut_count"],
        "mean_k": mean_k,
        "mean_v": mean_v,
        "block_remaining": plan["block_remaining"],
        "token_ids": plan["token_ids"],
        "token_start": plan["token_start"],
        "token_count": plan["token_count"],
    }


_SOL3_PER_TENSOR_V_INPUTS = {
    _RawRecipeKind.FP8: _sol3_fp8_inputs,
    _RawRecipeKind.BF16_FP8: _sol3_bf16fp8_inputs,
    _RawRecipeKind.INT8_FP8: _sol3_i8fp8_inputs,
}

# (Q/K, V) formats with a Sol^3 row; MXFP8 is FP8 under E8M0 scale modes. A GPU has rows for its
# native FP8 only (FNUZ on gfx942), which the per-tensor builders quantize to.
_SOL3_FORMATS = frozenset(
    {
        (AttentionFormat.BF16, AttentionFormat.BF16),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3),
        (AttentionFormat.BF16, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.FP8_E4M3, AttentionFormat.FP8_E4M3),
        (AttentionFormat.FP8_E4M3_FNUZ, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.INT8, AttentionFormat.FP8_E4M3),
        (AttentionFormat.INT8, AttentionFormat.FP8_E4M3_FNUZ),
        (AttentionFormat.MXFP6, AttentionFormat.MXFP6),
        (AttentionFormat.MXFP4, AttentionFormat.MXFP4),
    }
)


def _sol3_mxfp8_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
    softmax_scale: float,
    tile_n: int,
) -> tuple[tuple, dict]:
    """The quantized operands of an MXFP8 Sol^3 launch, split as _sol3_mxfp6_inputs splits them.

    Q and K are rotated and quantized to MXFP8 as mha_v4 does, K less its smoothing shift, and V
    is quantized per tensor. The pooled K goes through K's quantizer and shift too, with E8M0
    scales of its own, zero-padded to a whole tile for the reason _sol_attn_pad_to_tile gives;
    the pooled V takes V's scale.
    """
    q_quantized, q_descale = quantize_mxfp8_q(q, mha_v4_q_multiplier(softmax_scale))
    k_quantized, k_descale = quantize_mxfp8_k(k, k_mean)
    v_quantized, v_descale = quantize_fp8(v)
    blocks = plan["mean_k"].shape[1]
    mean_k, mean_k_scale = quantize_mxfp8_k(
        _sol_attn_pad_to_tile(plan["mean_k"], tile_n), k_mean
    )
    mean_v = quantize_fp8_under_scale(plan["mean_v"], v_descale)
    fp8 = AttentionFormat.FP8_E4M3
    args = (
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        fp8,
        fp8,
        fp8,
    )
    return args, {
        "kv_block_indices": plan["kv_block_indices"],
        "lut_start": plan["lut_start"],
        "lut_count": plan["lut_count"],
        "mean_k": mean_k[:, :blocks],
        "mean_v": mean_v,
        "mean_k_scale": mean_k_scale,
        "block_remaining": plan["block_remaining"],
        "token_ids": plan["token_ids"],
        "token_start": plan["token_start"],
        "token_count": plan["token_count"],
    }


def _sol3_mxfp6_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
    softmax_scale: float,
    tile_n: int,
) -> tuple[tuple, dict]:
    """The quantized operands of an MXFP6 Sol^3 launch: mha_v4_packed's positional arguments up
    to the formats, and its routing and pooled keyword arguments.

    The pooled K and V are the plan's block means through the MXFP6 packers, K's less the
    smoothing shift its exact pass subtracts. The token pass reads V from an FP8 copy with one
    power-of-two scale per channel, since packed MXFP6 V cannot be gathered by key. A plan routed
    with v_absmax has V's channel maxima already, so one read of V writes both V images.
    """
    q_quantized, q_descale = quantize_mxfp6_q(q, mha_v4_q_multiplier(softmax_scale))
    k_raw, k_descale_raw = quantize_mxfp6_k(k, k_mean)
    k_quantized, k_descale = mxfp6_k_view(
        k_raw, k_descale_raw, k.shape[0], k.shape[1], k.shape[2]
    )
    if plan.get("v_absmax") is not None:
        v_quantized, v_descale, v_tok, v_tok_scale = quantize_v_mxfp6_fp6_p_fp8_e8m0(
            v, plan["v_absmax"]
        )
    else:
        v_quantized, v_descale = quantize_v_mxfp6_fp6_p(v)
        v_tok, v_tok_scale = quantize_v_fp8_e8m0(v)
    pooled_k = plan["mean_k"]
    if k_mean is not None:
        pooled_k = (pooled_k.float() - k_mean.float().unsqueeze(1)).to(torch.bfloat16)
    mean_k, _ = _sol_attn_pack_k(pooled_k, "mxfp6", tile_n)
    blocks = plan["mean_v"].shape[1]
    mean_v, mean_v_scale = quantize_v_mxfp6_fp6_p(
        _sol_attn_pad_to_tile(plan["mean_v"], tile_n)
    )
    mxfp6 = AttentionFormat.MXFP6
    args = (
        q_quantized,
        k_quantized,
        v_quantized,
        q_descale,
        k_descale,
        v_descale,
        mxfp6,
        mxfp6,
        mxfp6,
    )
    kwargs = {
        "kv_block_indices": plan["kv_block_indices"],
        "lut_start": plan["lut_start"],
        "lut_count": plan["lut_count"],
        "mean_k": mean_k,
        "mean_v": mean_v[:, :blocks],
        "mean_v_scale": mean_v_scale,
        "block_remaining": plan["block_remaining"],
        "token_ids": plan["token_ids"],
        "token_start": plan["token_start"],
        "token_count": plan["token_count"],
        "v_tok": v_tok,
        "v_tok_scale": v_tok_scale,
    }
    return args, kwargs


def _sol3_mxfp4_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: dict,
    k_mean: Optional[Tensor],  # noqa: UP045
    softmax_scale: float,
    tile_n: int,
) -> tuple[tuple, dict]:
    """The quantized operands of an MXFP4 Sol^3 launch, split as _sol3_mxfp6_inputs splits them.

    Q, K and V are quantized as mha_v4_sol's MXFP4 row quantizes them, K less its smoothing
    shift, and the pooled K and V are the plan's block means through the same packers, each with
    E8M0 scales of its own. The token pass reads V from an FP8 copy with one power-of-two scale
    per channel, since packed MXFP4 V cannot be gathered by key. A plan routed with v_absmax has
    V's channel maxima already, so one read of V writes both V images.
    """
    q_quantized, q_descale = quantize_mxfp4_q(q, mha_v4_q_multiplier(softmax_scale))
    k_raw, k_descale = quantize_mxfp4_k(k, k_mean)
    if plan.get("v_absmax") is not None:
        v_raw, v_descale, v_tok, v_tok_scale = quantize_v_mxfp4_fp6_p_fp8_e8m0(
            v, plan["v_absmax"]
        )
    else:
        v_raw, v_descale = quantize_v_mxfp4_fp6_p(v)
        v_tok, v_tok_scale = quantize_v_fp8_e8m0(v)
    pooled_k = plan["mean_k"]
    if k_mean is not None:
        pooled_k = (pooled_k.float() - k_mean.float().unsqueeze(1)).to(torch.bfloat16)
    mean_k, mean_k_scale = _sol_attn_pack_k(pooled_k, "mxfp4", tile_n)
    blocks = plan["mean_v"].shape[1]
    mean_v_raw, mean_v_scale = quantize_v_mxfp4_fp6_p(
        _sol_attn_pad_to_tile(plan["mean_v"], tile_n)
    )
    mxfp4 = AttentionFormat.MXFP4
    args = (
        q_quantized,
        mxfp4_k_view(k_raw, k_descale),
        mxfp4_v_view(v_raw, v_descale, k.shape[1]),
        q_descale,
        k_descale,
        v_descale,
        mxfp4,
        mxfp4,
        mxfp4,
    )
    kwargs = {
        "kv_block_indices": plan["kv_block_indices"],
        "lut_start": plan["lut_start"],
        "lut_count": plan["lut_count"],
        "mean_k": mean_k,
        "mean_v": mxfp4_v_view(mean_v_raw, mean_v_scale, blocks),
        "mean_k_scale": mean_k_scale,
        "mean_v_scale": mean_v_scale,
        "block_remaining": plan["block_remaining"],
        "token_ids": plan["token_ids"],
        "token_start": plan["token_start"],
        "token_count": plan["token_count"],
        "v_tok": v_tok,
        "v_tok_scale": v_tok_scale,
    }
    return args, kwargs
