# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused input-scaled RMSNorm and routing reduction for Muse Spark."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fmath

from .kernels_common import kernel_signature
from .muse_residual_gate import _tdm_move_row
from .tensor_shim import ptr_buf_tensor

_TOP_K = 8
_VECTOR_WIDTH = 8
# Heuristic token swizzle (groups of 128, 8 ways), not from a recorded sweep.
_SWIZZLE_GROUP = 128
_SWIZZLE_WAYS = 8
# The rows combine is gfx1250-only (TDM row loads, wave32).
_WAVE_SIZE = 32
_BLOCK_SIZE = _TOP_K * _WAVE_SIZE


def _wave_inverse_rms(sumsq, width, eps, wave_size):
    for offset in range(wave_size.bit_length() - 1):
        sumsq = sumsq + sumsq.shuffle_xor((wave_size // 2) >> offset, wave_size)
    return fmath.rsqrt(sumsq * (1.0 / width) + eps)


def _named_kernel(body, path, **params):
    """Build ``body`` as a kernel named for the public op, path and config.

    Profiles show only this symbol. The epsilon stays out of it: it is a model
    constant, and its float spelling is not a valid symbol.
    """
    name = f"flydsl_muse_post_expert_combine_{path}_{kernel_signature(**params)}"
    return flyc.kernel(name=name)(body)


def _muse_post_expert_combine(
    slots: fx.Tensor,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    wave_size: fx.Constexpr[int],
    use_tdm: fx.Constexpr[bool],
):
    @fx.struct
    class Scratch:
        rows: fx.Array[fx.BFloat16, _TOP_K * width, 16]
        inverse_rms: fx.Array[fx.Float32, _TOP_K, 16]

    allocator = fx.SharedAllocator()
    state = allocator.allocate(Scratch).peek()
    shared, inv = state.rows.ptr, state.inverse_rms.ptr
    token, tid = fx.block_idx.x, fx.thread_idx.x
    slot, lane = tid // wave_size, tid % wave_size
    block_size = _TOP_K * wave_size
    scores = scores + fx.Int64(token) * _TOP_K
    bf16_vector = fx.Vector.make_type(_VECTOR_WIDTH, fx.BFloat16)

    if fx.const_expr(use_tdm):
        _tdm_move_row(slots, shared, token, _TOP_K * width, _TOP_K, False)
        fx.rocdl.s_wait_tensorcnt(0)
        fx.barrier()
        source, destination = shared, shared
    else:
        source = fx.get_iter(slots) + fx.Int64(token) * (_TOP_K * width)
        destination = fx.get_iter(output) + fx.Int64(token) * width

    # One wave scales and reduces each expert slot. The scaled values stay in LDS.
    sumsq = fx.Float32(0.0)
    for chunk in fx.range_constexpr(width // (wave_size * _VECTOR_WIDTH)):
        col = (lane + chunk * wave_size) * _VECTOR_WIDTH
        offset = slot * width + col
        value = fx.ptr_load(source + offset, bf16_vector).to(fx.Float32)
        weight = fx.ptr_load(gamma + col, bf16_vector).to(fx.Float32)
        bf16 = (value * weight).to(fx.BFloat16)
        fx.ptr_store(bf16.ir_value(), shared + offset)
        scaled = bf16.to(fx.Float32)
        sumsq = sumsq + (scaled * scaled).reduce(fx.ReductionOp.ADD)

    inverse = _wave_inverse_rms(sumsq, width, eps, wave_size)
    if lane == 0:
        fx.ptr_store(inverse.ir_value(), inv + slot)
    fx.barrier()

    # Preserve the FP32 route weighting and normalization through the final sum.
    for chunk in fx.range_constexpr(width // (block_size * _VECTOR_WIDTH)):
        col = (tid + chunk * block_size) * _VECTOR_WIDTH
        acc = fx.Vector.from_elements([fx.Float32(0.0)] * _VECTOR_WIDTH, fx.Float32)
        for expert in fx.range_constexpr(_TOP_K):
            val = fx.ptr_load(shared + expert * width + col, bf16_vector).to(fx.Float32)
            score = fx.ptr_load(scores + expert, fx.Float32.ir_type)
            rrms = fx.ptr_load(inv + expert, fx.Float32.ir_type)
            acc = acc + (val * fx.Float32(score)) * fx.Float32(rrms)
        # A thread owns all reads and the output store for these columns.
        fx.ptr_store(acc.to(fx.BFloat16).ir_value(), destination + col)
    if fx.const_expr(use_tdm):
        fx.barrier()
        _tdm_move_row(output, shared, token, width, _TOP_K, True)
        fx.rocdl.s_wait_tensorcnt(0)


def _muse_post_expert_combine_vmem_staged(
    slots: fx.Tensor,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    full_swizzle_tokens: fx.Int32,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    wave_size: fx.Constexpr[int],
):
    half_width = width // 2

    @fx.struct
    class Scratch:
        rows: fx.Array[fx.BFloat16, _TOP_K * half_width, 16]
        coefficients: fx.Array[fx.Float32, _TOP_K, 16]

    state = fx.SharedAllocator().allocate(Scratch).peek()
    shared, coefficients = state.rows.ptr, state.coefficients.ptr
    token, tid = fx.block_idx.x, fx.thread_idx.x
    # Spread consecutive blocks over the token group. Keep a partial final
    # group in token order so every active block stays within bounds.
    group_base = token // _SWIZZLE_GROUP * _SWIZZLE_GROUP
    within_group = token % _SWIZZLE_GROUP
    swizzled = (
        group_base
        + within_group % _SWIZZLE_WAYS * (_SWIZZLE_GROUP // _SWIZZLE_WAYS)
        + within_group // _SWIZZLE_WAYS
    )
    token = (group_base < full_swizzle_tokens).select(swizzled, token)
    slot, lane = tid // wave_size, tid % wave_size
    source = fx.get_iter(slots) + fx.Int64(token) * (_TOP_K * width)
    destination = fx.get_iter(output) + fx.Int64(token) * width
    scores = scores + fx.Int64(token) * _TOP_K
    bf16_vector = fx.Vector.make_type(_VECTOR_WIDTH, fx.BFloat16)

    # Stage only 32 KiB of activations in LDS. Keep the second column half in
    # registers while the waves combine the first half.
    half_chunks = half_width // (wave_size * _VECTOR_WIDTH)
    second_half = []
    sumsq = fx.Float32(0.0)
    for chunk in fx.range_constexpr(2 * half_chunks):
        col = (lane + chunk * wave_size) * _VECTOR_WIDTH
        value = fx.generic_load(
            source + slot * width + col, count=_VECTOR_WIDTH, nontemporal=True
        ).to(fx.Float32)
        weight = fx.ptr_load(gamma + col, bf16_vector).to(fx.Float32)
        bf16 = (value * weight).to(fx.BFloat16)
        if fx.const_expr(chunk < half_chunks):
            fx.ptr_store(bf16.ir_value(), shared + slot * half_width + col)
        else:
            second_half.append(bf16)
        scaled = bf16.to(fx.Float32)
        sumsq = sumsq + (scaled * scaled).reduce(fx.ReductionOp.ADD)

    inverse = _wave_inverse_rms(sumsq, width, eps, wave_size)
    if lane == 0:
        score = fx.Float32(fx.ptr_load(scores + slot, fx.Float32.ir_type))
        fx.ptr_store((inverse * score).ir_value(), coefficients + slot)
    fx.barrier()

    output_vector = _VECTOR_WIDTH // 2
    out_type = fx.Vector.make_type(output_vector, fx.BFloat16)
    col = tid * output_vector
    coeffs = [
        fx.Float32(fx.ptr_load(coefficients + expert, fx.Float32.ir_type))
        for expert in range(_TOP_K)
    ]
    for half in fx.range_constexpr(2):
        if fx.const_expr(half == 1):
            fx.barrier()
            for chunk in fx.range_constexpr(half_chunks):
                offset = slot * half_width + (lane + chunk * wave_size) * _VECTOR_WIDTH
                fx.ptr_store(second_half[chunk].ir_value(), shared + offset)
            fx.barrier()
        acc = fx.Vector.from_elements([fx.Float32(0.0)] * output_vector, fx.Float32)
        for expert in fx.range_constexpr(_TOP_K):
            val = fx.ptr_load(shared + expert * half_width + col, out_type).to(
                fx.Float32
            )
            acc = acc + val * coeffs[expert]
        fx.ptr_store(
            acc.to(fx.BFloat16).ir_value(), destination + half * half_width + col
        )


@flyc.jit
def _launch_post_expert_combine(
    slots: fx.Tensor,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    tokens: fx.Int32,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    wave_size: fx.Constexpr[int],
    use_tdm: fx.Constexpr[bool],
    stream: fx.Stream,
    use_staged_vmem: fx.Constexpr[bool] = False,
):
    if fx.const_expr(use_staged_vmem):
        kernel = _named_kernel(
            _muse_post_expert_combine_vmem_staged,
            "vmem_staged",
            w=width,
            ws=wave_size,
        )(
            slots,
            scores,
            gamma,
            output,
            tokens // _SWIZZLE_GROUP * _SWIZZLE_GROUP,
            width,
            eps,
            wave_size,
        )
    else:
        kernel = _named_kernel(
            _muse_post_expert_combine,
            "tdm" if use_tdm else "vmem",
            w=width,
            ws=wave_size,
        )(slots, scores, gamma, output, width, eps, wave_size, use_tdm)
    kernel.launch(grid=(tokens, 1, 1), block=(_TOP_K * wave_size, 1, 1), stream=stream)


@flyc.kernel
def _muse_post_expert_combine_rows(
    rows: fx.Tensor,
    row_map: fx.Pointer,
    valid_tokens: fx.Pointer,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    num_rows: fx.Int32,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
):
    """The combine above, reading each slot from a grouped expert row.

    ``row_map[token * 8 + slot]`` is the slot's row in ``rows`` or negative for
    a zero slot (another rank's expert). Tokens at or past ``valid_tokens[0]``
    (when the pointer is set) read only zero slots, so their output is zero.
    The arithmetic is the slot kernel's, so the outputs match it bit for bit.
    """

    @fx.struct
    class Scratch:
        rows: fx.Array[fx.BFloat16, _TOP_K * width, 16]
        inverse_rms: fx.Array[fx.Float32, _TOP_K, 16]

    allocator = fx.SharedAllocator()
    state = allocator.allocate(Scratch).peek()
    shared, inv = state.rows.ptr, state.inverse_rms.ptr
    token, tid = fx.block_idx.x, fx.thread_idx.x
    slot, lane = tid // _WAVE_SIZE, tid % _WAVE_SIZE
    scores = scores + fx.Int64(token) * _TOP_K
    bf16_vector = fx.Vector.make_type(_VECTOR_WIDTH, fx.BFloat16)

    limit = fx.Int32(0x7FFFFFFF)
    if fx.Int64(fx.ptrtoint(valid_tokens)) != 0:
        limit = fx.Int32(ptr_buf_tensor(valid_tokens)[0])
    route = fx.Int32(ptr_buf_tensor(row_map)[fx.Int32(token) * _TOP_K + slot])
    # A dead slot (another rank's expert, or a token past the bound) reads the
    # row past the end of ``rows``: the TDM fills out-of-bounds boxes with zeros.
    live = (fx.Int32(token) < limit).select(route >= fx.Int32(0), False)
    route = live.select(route, fx.Int32(num_rows))
    tile = (1, width)
    box = fx.make_layout(tile, (width, 1))
    slot_box = fx.make_view(
        shared + slot * width, fx.make_layout((tile, 1), ((width, 1), width))
    )
    atom, coords = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(), rows, box, tile, num_warps=1
    )
    grid_rows = fx.zipped_divide(coords, tile)[None, (None, 0)]
    local, global_ = fx.rocdl.cdna5.tdm_partition(
        atom, 0, fx.make_layout(1, 1), slot_box, grid_rows
    )
    fx.copy(atom, global_[None, route], local[None, 0])
    fx.rocdl.s_wait_tensorcnt(0)

    # One wave scales and reduces its slot. The scaled values stay in LDS.
    sumsq = fx.Float32(0.0)
    for chunk in fx.range_constexpr(width // (_WAVE_SIZE * _VECTOR_WIDTH)):
        col = (lane + chunk * _WAVE_SIZE) * _VECTOR_WIDTH
        ptr = shared + slot * width + col
        value = fx.ptr_load(ptr, bf16_vector).to(fx.Float32)
        weight = fx.ptr_load(gamma + col, bf16_vector).to(fx.Float32)
        bf16 = (value * weight).to(fx.BFloat16)
        fx.ptr_store(bf16.ir_value(), ptr)
        scaled = bf16.to(fx.Float32)
        sumsq = sumsq + (scaled * scaled).reduce(fx.ReductionOp.ADD)

    inverse = _wave_inverse_rms(sumsq, width, eps, _WAVE_SIZE)
    if lane == 0:
        fx.ptr_store(inverse.ir_value(), inv + slot)
    fx.barrier()

    for chunk in fx.range_constexpr(width // (_BLOCK_SIZE * _VECTOR_WIDTH)):
        col = (tid + chunk * _BLOCK_SIZE) * _VECTOR_WIDTH
        acc = fx.Vector.from_elements([fx.Float32(0.0)] * _VECTOR_WIDTH, fx.Float32)
        for expert in fx.range_constexpr(_TOP_K):
            val = fx.ptr_load(shared + expert * width + col, bf16_vector).to(fx.Float32)
            score = fx.ptr_load(scores + expert, fx.Float32.ir_type)
            rrms = fx.ptr_load(inv + expert, fx.Float32.ir_type)
            acc = acc + (val * fx.Float32(score)) * fx.Float32(rrms)
        fx.ptr_store(acc.to(fx.BFloat16).ir_value(), shared + col)
    fx.barrier()
    _tdm_move_row(output, shared, token, width, _TOP_K, True)
    fx.rocdl.s_wait_tensorcnt(0)


@flyc.jit
def _launch_post_expert_combine_rows(
    rows: fx.Tensor,
    row_map: fx.Pointer,
    valid_tokens: fx.Pointer,
    scores: fx.Pointer,
    gamma: fx.Pointer,
    output: fx.Tensor,
    tokens: fx.Int32,
    num_rows: fx.Int32,
    width: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    stream: fx.Stream,
):
    _muse_post_expert_combine_rows(
        rows, row_map, valid_tokens, scores, gamma, output, num_rows, width, eps
    ).launch(grid=(tokens, 1, 1), block=(_BLOCK_SIZE, 1, 1), stream=stream)
