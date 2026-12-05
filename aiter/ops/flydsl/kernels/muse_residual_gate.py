# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-dispatch FlyDSL implementation of the Muse Spark norm/gate/norm path."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath

_WAVE_SIZE = 32
_VECTOR_WIDTH = 4
_TDM_BLOCK_SIZE = 128
_TDM_SMALL_BLOCK_SIZE = 256
_VMEM_BLOCK_SIZE = 256


def _load_vector(ptr, dtype, streaming):
    if fx.const_expr(streaming):
        return fx.generic_load(ptr, count=_VECTOR_WIDTH, nontemporal=True)
    return fx.ptr_load(ptr, fx.Vector.make_type(_VECTOR_WIDTH, dtype))


def _store_vector(ptr, value, streaming):
    if fx.const_expr(streaming):
        fx.generic_store(ptr, value, nontemporal=True)
    else:
        fx.ptr_store(value.ir_value(), ptr)


def _fuse_row(
    stream,
    branch,
    alpha,
    beta,
    pre_weight,
    post_weight,
    residual,
    normalized,
    allocator,
    hidden,
    block_size,
    post_eps,
    pre_eps,
    weighted_post,
    streaming,
):
    reducer = fx.coop.BlockReduce[fx.Float32, block_size]
    post_scratch = allocator.allocate(reducer.SharedStorage).peek()
    pre_scratch = allocator.allocate(reducer.SharedStorage).peek()
    tid = fx.thread_idx.x
    vectors_per_thread = hidden // (block_size * _VECTOR_WIDTH)
    branch_values = []
    branch_square = fx.Float32(0.0)

    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        y = _load_vector(branch + col, fx.BFloat16, streaming).to(fx.Float32)
        if fx.const_expr(weighted_post):
            weight = _load_vector(post_weight + col, fx.BFloat16, False)
            y = (y * weight.to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
        branch_values.append(y)
        branch_square = branch_square + (y * y).reduce(fx.ReductionOp.ADD)

    post_sum = reducer(branch_square, fx.ReductionOp.ADD, storage=post_scratch)
    post_inv = fmath.rsqrt(post_sum * (1.0 / hidden) + post_eps)
    residual_values = []
    residual_square = fx.Float32(0.0)

    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        x = _load_vector(stream + col, fx.Float32, streaming)
        a = _load_vector(alpha + col, fx.Float32, False)
        b = _load_vector(beta + col, fx.Float32, False)
        y = (branch_values[chunk] * post_inv).to(fx.BFloat16).to(fx.Float32)
        mixed = a * x + b * y
        residual_values.append(mixed)
        residual_square = residual_square + (mixed * mixed).reduce(fx.ReductionOp.ADD)
        _store_vector(residual + col, mixed, streaming)

    pre_sum = reducer(residual_square, fx.ReductionOp.ADD, storage=pre_scratch)
    pre_inv = fmath.rsqrt(pre_sum * (1.0 / hidden) + pre_eps)
    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        weight = _load_vector(pre_weight + col, fx.BFloat16, False).to(fx.Float32)
        output = (residual_values[chunk] * pre_inv * weight).to(fx.BFloat16)
        _store_vector(normalized + col, output, streaming)


@flyc.kernel
def _muse_norm_gate_vmem(
    stream: fx.Pointer,
    branch: fx.Pointer,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Pointer,
    normalized: fx.Pointer,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    streaming: fx.Constexpr[bool],
):
    offset = fx.Int64(fx.block_idx.x) * hidden
    _fuse_row(
        stream + offset,
        branch + offset,
        alpha,
        beta,
        pre_weight,
        post_weight,
        residual + offset,
        normalized + offset,
        fx.SharedAllocator(),
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
        streaming,
    )


def _tdm_move_row(tensor, shared, row, hidden, waves, store):
    tile = (1, hidden)
    box = fx.make_layout(tile, (hidden, 1))
    shared_box = fx.make_view(shared, fx.make_layout((tile, 1), ((hidden, 1), hidden)))
    transfer = fx.rocdl.TensorStore() if store else fx.rocdl.TensorLoad()
    atom, coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
        transfer, tensor, box, tile, num_warps=waves
    )
    rows = fx.zipped_divide(coords, tile)[None, (None, 0)]
    wave = fx.thread_idx.x // _WAVE_SIZE
    local, global_ = fx.rocdl.cdna5.tdm_partition(
        atom, wave, fx.make_layout(waves, 1), shared_box, rows
    )
    if fx.const_expr(store):
        fx.copy(atom, local[None, 0], global_[None, row])
    else:
        fx.copy(atom, global_[None, row], local[None, 0])


@flyc.kernel
def _muse_norm_gate_tdm(
    stream: fx.Tensor,
    branch: fx.Tensor,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Tensor,
    normalized: fx.Tensor,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
):
    @fx.struct
    class TileStorage:
        fp32: fx.Array[fx.Float32, hidden, 16]
        bf16: fx.Array[fx.BFloat16, hidden, 16]

    allocator = fx.SharedAllocator()
    storage = allocator.allocate(TileStorage).peek()
    x, y = storage.fp32.ptr, storage.bf16.ptr
    row = fx.block_idx.x
    waves = block_size // _WAVE_SIZE

    _tdm_move_row(stream, x, row, hidden, waves, False)
    _tdm_move_row(branch, y, row, hidden, waves, False)
    # The TDM box becomes visible to the LDS consumers after tensor completion.
    fx.rocdl.s_wait_tensorcnt(0)
    fx.barrier()

    _fuse_row(
        x,
        y,
        alpha,
        beta,
        pre_weight,
        post_weight,
        x,
        y,
        allocator,
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
        False,
    )
    fx.barrier()
    _tdm_move_row(residual, x, row, hidden, waves, True)
    _tdm_move_row(normalized, y, row, hidden, waves, True)
    # Keep the LDS tiles live until both TDM stores have consumed them.
    fx.rocdl.s_wait_tensorcnt(0)


@flyc.jit
def _launch_vmem(
    stream: fx.Pointer,
    branch: fx.Pointer,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Pointer,
    normalized: fx.Pointer,
    n_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    streaming: fx.Constexpr[bool],
    gpu_stream: fx.Stream,
):
    _muse_norm_gate_vmem(
        stream,
        branch,
        alpha,
        beta,
        pre_weight,
        post_weight,
        residual,
        normalized,
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
        streaming,
    ).launch(grid=(n_rows, 1, 1), block=(block_size, 1, 1), stream=gpu_stream)


@flyc.jit
def _launch_tdm(
    stream: fx.Tensor,
    branch: fx.Tensor,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Tensor,
    normalized: fx.Tensor,
    n_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    gpu_stream: fx.Stream,
):
    _muse_norm_gate_tdm(
        stream,
        branch,
        alpha,
        beta,
        pre_weight,
        post_weight,
        residual,
        normalized,
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
    ).launch(grid=(n_rows, 1, 1), block=(block_size, 1, 1), stream=gpu_stream)
