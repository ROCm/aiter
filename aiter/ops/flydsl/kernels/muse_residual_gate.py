# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-dispatch FlyDSL implementation of the Muse Spark norm/gate/norm path."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.expr import math as fmath

from .dpp_utils import update_dpp_i32
from .kernels_common import kernel_signature
from .tensor_shim import buf_copy_store, ptr_buf_tensor

_WAVE_SIZE = 32
_VECTOR_WIDTH = 4
_TDM_BLOCK_SIZE = 128
_TDM_SMALL_BLOCK_SIZE = 512
_TDM_PREFETCH_BLOCK_SIZE = 64
_VMEM_BLOCK_SIZE = 256
_VMEM_BLOCK_SIZE_GFX950 = 512
_VMEM_ROWS_PER_BLOCK_GFX950 = 2
_VMEM_WAVES_PER_ROW_GFX950 = 4
_VMEM_WAVE_SIZE_GFX950 = 64
_GFX950_BUFFER_NONTEMPORAL = 2


def _named_kernel(body, path, **params):
    """Build ``body`` as a kernel named for the public op, path and config.

    Profiles show only this symbol. The epsilons stay out of it: they are model
    constants, and their float spelling is not a valid symbol.
    """
    name = f"flydsl_muse_residual_gate_rmsnorm_{path}_{kernel_signature(**params)}"
    return flyc.kernel(name=name)(body)


def _dpp_f32(value, old, ctrl, row_mask=0xF):
    return fx.Int32(
        update_dpp_i32(
            old.bitcast(fx.Int32),
            value.bitcast(fx.Int32),
            ctrl,
            row_mask,
            0xF,
            True,
        )
    ).bitcast(fx.Float32)


def _gfx950_row_sum(value, scratch, tid):
    # Lane 63 holds the wave sum after the intra-row shifts and row broadcasts.
    zero = fx.Float32(0.0)
    for shift in (8, 4, 2, 1):
        value = value + _dpp_f32(value, zero, 0x110 + shift)
    value = value + _dpp_f32(value, value, 0x142, row_mask=0xA)
    value = value + _dpp_f32(value, zero, 0x143)

    waves = _VMEM_WAVES_PER_ROW_GFX950
    row_wave = fx.thread_idx.x // (_VMEM_WAVE_SIZE_GFX950 * waves) * waves
    wave = tid // _VMEM_WAVE_SIZE_GFX950
    lane = tid % _VMEM_WAVE_SIZE_GFX950
    # FlyDSL 0.5.5 has no predicated typed store in this helper. Keep the
    # lane-leader write conditional while every wave reaches the barrier.
    leader = scf.IfOp(fx.as_ir_value(lane == _VMEM_WAVE_SIZE_GFX950 - 1), [])
    with ir.InsertionPoint(leader.then_block):
        fx.ptr_store(value.ir_value(), scratch + row_wave + wave)
        scf.YieldOp([])
    fx.barrier()
    sums = fx.ptr_load(scratch + row_wave, fx.Vector.make_type(waves, fx.Float32))
    return sums.reduce(fx.ReductionOp.ADD)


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
    gfx950_tiled=False,
    coeffs=None,
    reload=False,
    residual_bf16=None,
    write_bf16=False,
):
    tid = fx.thread_idx.x
    if fx.const_expr(gfx950_tiled):
        n_waves = _VMEM_ROWS_PER_BLOCK_GFX950 * _VMEM_WAVES_PER_ROW_GFX950

        @fx.struct
        class WaveSums:
            post: fx.Array[fx.Float32, n_waves, 16]
            pre: fx.Array[fx.Float32, n_waves, 16]

        scratch = allocator.allocate(WaveSums).peek()
        tid %= block_size
        residual_buf = ptr_buf_tensor(
            residual, fx.Float32, n=hidden // _VECTOR_WIDTH, unit_elems=_VECTOR_WIDTH
        )
        normalized_buf = ptr_buf_tensor(
            normalized, fx.BFloat16, n=hidden // _VECTOR_WIDTH, unit_elems=_VECTOR_WIDTH
        )
        if fx.const_expr(write_bf16):
            residual_bf16_buf = ptr_buf_tensor(
                residual_bf16,
                fx.BFloat16,
                n=hidden // _VECTOR_WIDTH,
                unit_elems=_VECTOR_WIDTH,
            )
        stream_values = []
    else:
        reducer = fx.coop.BlockReduce[fx.Float32, block_size]
        post_scratch = allocator.allocate(reducer.SharedStorage).peek()
        pre_scratch = allocator.allocate(reducer.SharedStorage).peek()
    vectors_per_thread = hidden // (block_size * _VECTOR_WIDTH)
    branch_values = []
    branch_square = fx.Float32(0.0)

    def load_branch(chunk, col):
        y = _load_vector(branch + col, fx.BFloat16, streaming).to(fx.Float32)
        if fx.const_expr(weighted_post):
            if coeffs is None:
                weight = _load_vector(post_weight + col, fx.BFloat16, False)
            else:
                weight = coeffs["post"][chunk]
            y = (y * weight.to(fx.Float32)).to(fx.BFloat16).to(fx.Float32)
        return y

    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        y = load_branch(chunk, col)
        # With reload, the LDS tiles hold the row, so later passes re-read it
        # instead of keeping it live in VGPRs.
        if fx.const_expr(not reload):
            branch_values.append(y)
        if fx.const_expr(gfx950_tiled):
            stream_values.append(_load_vector(stream + col, fx.Float32, streaming))
        branch_square = branch_square + (y * y).reduce(fx.ReductionOp.ADD)

    if fx.const_expr(gfx950_tiled):
        post_sum = _gfx950_row_sum(branch_square, scratch.post.ptr, tid)
    else:
        post_sum = reducer(branch_square, fx.ReductionOp.ADD, storage=post_scratch)
    post_inv = fmath.rsqrt(post_sum * (1.0 / hidden) + post_eps)
    residual_values = []
    residual_square = fx.Float32(0.0)

    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        if fx.const_expr(gfx950_tiled):
            x = stream_values[chunk]
        else:
            x = _load_vector(stream + col, fx.Float32, streaming)
        if coeffs is None:
            a = _load_vector(alpha + col, fx.Float32, False)
            b = _load_vector(beta + col, fx.Float32, False)
        else:
            a, b = coeffs["alpha"][chunk], coeffs["beta"][chunk]
        if fx.const_expr(reload):
            y = load_branch(chunk, col)
        else:
            y = branch_values[chunk]
        y = (y * post_inv).to(fx.BFloat16).to(fx.Float32)
        mixed = a * x + b * y
        if fx.const_expr(not reload):
            residual_values.append(mixed)
        residual_square = residual_square + (mixed * mixed).reduce(fx.ReductionOp.ADD)
        if fx.const_expr(gfx950_tiled):
            buf_copy_store(
                residual_buf,
                col // _VECTOR_WIDTH,
                mixed,
                fx.Float32,
                _VECTOR_WIDTH,
                cache_modifier=_GFX950_BUFFER_NONTEMPORAL,
            )
        else:
            _store_vector(residual + col, mixed, streaming)
        if fx.const_expr(write_bf16):
            # The optional BF16 copy of the residual, rounded to nearest even
            # like torch's FP32 to BF16 cast. It is stored straight from the
            # registers that already hold the row.
            mixed_bf16 = mixed.to(fx.BFloat16)
            if fx.const_expr(gfx950_tiled):
                buf_copy_store(
                    residual_bf16_buf,
                    col // _VECTOR_WIDTH,
                    mixed_bf16,
                    fx.BFloat16,
                    _VECTOR_WIDTH,
                )
            else:
                _store_vector(residual_bf16 + col, mixed_bf16, streaming)

    if fx.const_expr(gfx950_tiled):
        pre_sum = _gfx950_row_sum(residual_square, scratch.pre.ptr, tid)
    else:
        pre_sum = reducer(residual_square, fx.ReductionOp.ADD, storage=pre_scratch)
    pre_inv = fmath.rsqrt(pre_sum * (1.0 / hidden) + pre_eps)
    for chunk in range(vectors_per_thread):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        if coeffs is None:
            weight = _load_vector(pre_weight + col, fx.BFloat16, False)
        else:
            weight = coeffs["pre"][chunk]
        weight = weight.to(fx.Float32)
        if fx.const_expr(reload):
            mixed = _load_vector(residual + col, fx.Float32, False)
        else:
            mixed = residual_values[chunk]
        output = (mixed * pre_inv * weight).to(fx.BFloat16)
        if fx.const_expr(gfx950_tiled):
            buf_copy_store(
                normalized_buf, col // _VECTOR_WIDTH, output, fx.BFloat16, _VECTOR_WIDTH
            )
        else:
            _store_vector(normalized + col, output, streaming)


def _muse_norm_gate_vmem(
    stream: fx.Pointer,
    branch: fx.Pointer,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Pointer,
    normalized: fx.Pointer,
    residual_bf16: fx.Pointer,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    streaming: fx.Constexpr[bool],
    gfx950_tiled: fx.Constexpr[bool],
    write_bf16: fx.Constexpr[bool],
):
    row = fx.block_idx.x
    if fx.const_expr(gfx950_tiled):
        row = row * _VMEM_ROWS_PER_BLOCK_GFX950 + fx.thread_idx.x // block_size
    offset = fx.Int64(row) * hidden
    row_bf16 = None
    if fx.const_expr(write_bf16):
        row_bf16 = residual_bf16 + offset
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
        gfx950_tiled,
        residual_bf16=row_bf16,
        write_bf16=write_bf16,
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


def _muse_norm_gate_tdm(
    stream: fx.Tensor,
    branch: fx.Tensor,
    alpha: fx.Pointer,
    beta: fx.Pointer,
    pre_weight: fx.Pointer,
    post_weight: fx.Pointer,
    residual: fx.Tensor,
    normalized: fx.Tensor,
    residual_bf16: fx.Pointer,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    prefetch_coeff: fx.Constexpr[bool],
    reload: fx.Constexpr[bool],
    write_bf16: fx.Constexpr[bool],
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
    # The optional BF16 copy goes to global memory directly, not through an LDS
    # tile and a third TDM store: another 16 KiB tile per row would cost
    # residency. Its row address is formed here, ahead of the row transfer.
    row_bf16 = None
    if fx.const_expr(write_bf16):
        row_bf16 = residual_bf16 + fx.Int64(row) * hidden

    def load_rows():
        _tdm_move_row(stream, x, row, hidden, waves, False)
        _tdm_move_row(branch, y, row, hidden, waves, False)

    # Issue prefetched coefficient loads before the row transfer. In the other
    # order the compiler fetches their pointers from the kernel arguments only
    # after the TDM issue and stalls on that load there: 320-1,024 rows are
    # 2-8% slower, and 4-16% at 65-1,024 rows with post weights (gfx1250, CUDA
    # Graph). Only block 512 without post weights keeps the row first: its
    # few coefficient loads would just delay the transfer (65-192 rows +1-3%).
    coeff_first = prefetch_coeff and (
        weighted_post or block_size != _TDM_SMALL_BLOCK_SIZE
    )
    if fx.const_expr(not coeff_first):
        load_rows()
    coeffs = None
    if fx.const_expr(prefetch_coeff):
        # The coefficients land while the row transfer is in flight. That hides
        # their latency but holds them in VGPRs for the whole row, which lowers
        # occupancy, so the wrapper enables it only when every row fits in one
        # wave of resident workgroups.
        coeffs = {"alpha": [], "beta": [], "pre": [], "post": []}
        for chunk in fx.range_constexpr(hidden // (block_size * _VECTOR_WIDTH)):
            col = (fx.thread_idx.x + chunk * block_size) * _VECTOR_WIDTH
            coeffs["alpha"].append(_load_vector(alpha + col, fx.Float32, False))
            coeffs["beta"].append(_load_vector(beta + col, fx.Float32, False))
            coeffs["pre"].append(_load_vector(pre_weight + col, fx.BFloat16, False))
            if fx.const_expr(weighted_post):
                coeffs["post"].append(
                    _load_vector(post_weight + col, fx.BFloat16, False)
                )
    if fx.const_expr(coeff_first):
        load_rows()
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
        coeffs=coeffs,
        reload=reload,
        residual_bf16=row_bf16,
        write_bf16=write_bf16,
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
    residual_bf16: fx.Pointer,
    n_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    streaming: fx.Constexpr[bool],
    gpu_stream: fx.Stream,
    gfx950_tiled: fx.Constexpr[bool] = False,
    write_bf16: fx.Constexpr[bool] = False,
):
    rows_per_block = _VMEM_ROWS_PER_BLOCK_GFX950 if gfx950_tiled else 1
    kernel = _named_kernel(
        _muse_norm_gate_vmem,
        "vmem",
        h=hidden,
        b=block_size,
        wp=weighted_post,
        nt=streaming,
        tl=gfx950_tiled,
        # Only builds with the BF16 copy carry the suffix, so the names of
        # the other builds stay as they were.
        **({"rb": True} if write_bf16 else {}),
    )
    kernel(
        stream,
        branch,
        alpha,
        beta,
        pre_weight,
        post_weight,
        residual,
        normalized,
        residual_bf16,
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
        streaming,
        gfx950_tiled,
        write_bf16,
    ).launch(
        grid=(n_rows // rows_per_block, 1, 1),
        block=(block_size * rows_per_block, 1, 1),
        stream=gpu_stream,
    )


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
    residual_bf16: fx.Pointer,
    n_rows: fx.Int32,
    hidden: fx.Constexpr[int],
    block_size: fx.Constexpr[int],
    post_eps: fx.Constexpr[float],
    pre_eps: fx.Constexpr[float],
    weighted_post: fx.Constexpr[bool],
    prefetch_coeff: fx.Constexpr[bool],
    reload: fx.Constexpr[bool],
    gpu_stream: fx.Stream,
    write_bf16: fx.Constexpr[bool] = False,
):
    kernel = _named_kernel(
        _muse_norm_gate_tdm,
        "tdm",
        h=hidden,
        b=block_size,
        wp=weighted_post,
        pf=prefetch_coeff,
        rl=reload,
        **({"rb": True} if write_bf16 else {}),
    )
    kernel(
        stream,
        branch,
        alpha,
        beta,
        pre_weight,
        post_weight,
        residual,
        normalized,
        residual_bf16,
        hidden,
        block_size,
        post_eps,
        pre_eps,
        weighted_post,
        prefetch_coeff,
        reload,
        write_bf16,
    ).launch(grid=(n_rows, 1, 1), block=(block_size, 1, 1), stream=gpu_stream)
