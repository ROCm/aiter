# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Wave32 BF16/FP16 TDM GEMM with optional interleave and cluster split-K."""

import functools
import itertools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf, vector
from flydsl._mlir.dialects import math as mmath
from flydsl._mlir.dialects import rocdl as raw_rocdl
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl.cluster import (
    cluster_barrier,
    cluster_signal_once_per_wg,
    cluster_wait,
)
from flydsl.expr.typing import T

from .act import silu_mul_batch
from .gemm_a16w16_gfx950_utils import BlockSwizzle
from .gemm_a16w16_kernel_gfx1250 import CPOL_DEV
from .gemm_common_gfx1250 import prefetch_code_end, prefetch_kernel_code

WAVE_SIZE = 32
LDS_PAD = 8
NUM_XCDS = 8
NUM_PIDS_THRESHOLD = 256
GEMM_DTYPE_BF16 = 2
GEMM_DTYPE_FP16 = 3
GEMM_DTYPE_NAMES = {GEMM_DTYPE_BF16: "bf16", GEMM_DTYPE_FP16: "fp16"}
SUPPORTED_MMA = {GEMM_DTYPE_BF16: ((16, 16, 32),), GEMM_DTYPE_FP16: ((16, 16, 32),)}
GEMM_DTYPE_BITS = {GEMM_DTYPE_BF16: 16, GEMM_DTYPE_FP16: 16}
FRAGMENT_LOAD_BITS = 128
STORE_VEC_BITS = 128


def _validate_interleaved_tile(
    block_m,
    block_n,
    m_waves,
    n_waves,
    mma_m,
    mma_n,
    mma_k,
    elem_bits,
    b_k_contiguous,
    interleave,
):
    """Each quadrant must hide the independent loads of its next half-fragment."""
    if type(interleave) is not bool:
        raise ValueError("interleave must be bool")
    if not interleave:
        return
    m_steps = block_m // (m_waves * mma_m)
    n_steps = block_n // (n_waves * mma_n)
    half_m_steps, half_n_steps = (m_steps // 2, n_steps // 2)
    fragment_loads = mma_m * mma_k // WAVE_SIZE // (FRAGMENT_LOAD_BITS // elem_bits)
    if (
        not b_k_contiguous
        or m_steps % 2
        or n_steps % 2
        or (
            half_m_steps * half_n_steps
            < max(half_m_steps, half_n_steps) * fragment_loads
        )
    ):
        raise ValueError(
            "interleave requires NT and even quadrants with room for LDS loads"
        )


def validate_gemm_gfx1250_config(
    m,
    n,
    k,
    block_m,
    block_n,
    block_k,
    stages,
    m_waves,
    n_waves,
    group_m,
    dtype_id,
    mma_m,
    mma_n,
    mma_k,
    b_k_contiguous=True,
    split_k=1,
    interleave=False,
):
    values = (
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        stages,
        m_waves,
        n_waves,
        mma_m,
        mma_n,
        mma_k,
    )
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError(
            "dimensions, tiles, stages, wave counts and WMMA sizes must be positive integers"
        )
    supported_mma = SUPPORTED_MMA.get(dtype_id)
    mma = (mma_m, mma_n, mma_k)
    if supported_mma is None or mma not in supported_mma:
        dtype_name = GEMM_DTYPE_NAMES.get(dtype_id, "unknown")
        raise ValueError(f"unsupported WMMA {mma_m}x{mma_n}x{mma_k} for {dtype_name}")
    if type(group_m) is not int or group_m < 0:
        raise ValueError("group_m must be a nonnegative integer")
    if not 2 <= stages <= 33:
        raise ValueError("stages must be in [2, 33] (two TDM loads per stage)")
    if block_k not in (32, 64, 128, 256, 512):
        raise ValueError("block_k must be a power of two in [32, 512]")
    waves = m_waves * n_waves
    if waves > 32:
        raise ValueError("a workgroup cannot exceed 1024 threads")
    if block_m % (m_waves * mma_m) or block_n % (n_waves * mma_n) or block_k % mma_k:
        raise ValueError("tile dimensions must be divisible by the WMMA atom")
    if not (
        1 <= block_m // (m_waves * mma_m) <= 8
        and 1 <= block_n // (n_waves * mma_n) <= 8
    ):
        raise ValueError("each wave must compute 1..8 WMMA tiles along M and N")
    if block_m % waves or block_n % waves:
        raise ValueError("each wave must own a whole number of A and B rows")
    elem_bits = GEMM_DTYPE_BITS.get(dtype_id)
    if elem_bits is None or STORE_VEC_BITS % elem_bits:
        dtype_name = GEMM_DTYPE_NAMES.get(dtype_id, "unknown")
        raise ValueError(f"unsupported element size for {dtype_name}")
    _validate_interleaved_tile(
        block_m,
        block_n,
        m_waves,
        n_waves,
        mma_m,
        mma_n,
        mma_k,
        elem_bits,
        b_k_contiguous,
        interleave,
    )
    out_bits = elem_bits
    if STORE_VEC_BITS % out_bits:
        raise ValueError("the output tile must support whole-workgroup 16-byte stores")
    out_vec_elems = STORE_VEC_BITS // out_bits
    threads = waves * WAVE_SIZE
    if (
        block_n % out_vec_elems
        or threads % (block_n // out_vec_elems)
        or block_m * block_n % (threads * out_vec_elems)
    ):
        raise ValueError("the output tile must support whole-workgroup 16-byte stores")
    lds_pad = LDS_PAD * 16 // elem_bits
    a_stage_size = block_m * (block_k + lds_pad)
    b_stage_size = (
        block_n * (block_k + lds_pad)
        if b_k_contiguous
        else block_k * (block_n + lds_pad)
    )
    ab_bits = stages * (a_stage_size + b_stage_size) * elem_bits
    c_pitch = block_n + (STORE_VEC_BITS // out_bits if interleave else 0)
    c_bits = block_m * c_pitch * out_bits
    shared_bytes = (max(ab_bits, c_bits) + 7) // 8
    if shared_bytes > 320 * 1024:
        raise ValueError("pipeline exceeds gfx1250's 320 KiB LDS capacity")
    if type(split_k) is not int or split_k not in range(1, 10):
        raise ValueError("cluster split_k must be in 1..9")
    if k % (split_k * block_k):
        raise ValueError("K must be divisible by split_k * block_k")
    if k // split_k < (stages - 1) * block_k:
        raise ValueError("prefetch needs at least stages - 1 tiles in each K slice")
    n_blocks = (n + block_n - 1) // block_n
    if group_m * n_blocks > (2**32 - 1) // 2:
        raise ValueError("block swizzle offsets exceed the supported 32-bit range")


def make_gemm_a16w16_gfx1250_kernel_name(
    dtype_id,
    block_m,
    block_n,
    block_k,
    stages,
    m_waves,
    n_waves,
    group_m,
    has_bias,
    b_k_contiguous,
    mma_m,
    mma_n,
    mma_k,
    split_k,
    interleave=False,
    swiglu=False,
):
    dtype_name = GEMM_DTYPE_NAMES[dtype_id]
    layout = "nt" if b_k_contiguous else "nn"
    return f"hgemm_{dtype_name}_t{block_m}x{block_n}x{block_k}x{stages}_w{m_waves}x{n_waves}_gm{group_m}_bias{int(has_bias)}_l{layout}_sk{split_k}_mma{mma_m}x{mma_n}x{mma_k}{('_interleave' if interleave else '')}{('_fp32sk' if split_k > 1 else '')}{('_swiglu' if swiglu else '')}"


@functools.lru_cache(maxsize=128)
def build_gemm_gfx1250(
    dtype_id: int,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    m_waves: int,
    n_waves: int,
    group_m: int,
    has_bias: bool,
    b_k_contiguous: bool,
    mma_m: int,
    mma_n: int,
    mma_k: int,
    split_k: int = 1,
    interleave: bool = False,
    swiglu: bool = False,
    device_id: int = 0,
):
    # swiglu: N columns from swiglu_col on are (gate, up) pairs; those tiles store
    # silu(gate) * up, half as wide, to out2 instead of out.
    if swiglu and not (
        interleave and split_k == 1 and not has_bias and block_n % 32 == 0
    ):
        raise ValueError("swiglu needs interleave, split_k == 1 and no bias")
    # device_id participates in this cached factory's identity: a compiled
    # HIP module cannot be reused by a different device in the same process.
    elem_dtype = {GEMM_DTYPE_FP16: fx.Float16, GEMM_DTYPE_BF16: fx.BFloat16}.get(
        dtype_id
    )
    out_dtype = elem_dtype
    if elem_dtype is None:
        name = GEMM_DTYPE_NAMES.get(dtype_id, "unknown")
        raise ValueError(f"unsupported dtype_id={dtype_id} ({name})")
    elem_bits = GEMM_DTYPE_BITS[dtype_id]
    lds_pad = LDS_PAD * 16 // elem_bits
    out_bits = elem_bits
    out_vec_elems = STORE_VEC_BITS // out_bits
    frag_elems = mma_m * mma_k // WAVE_SIZE
    frag_load_elems = FRAGMENT_LOAD_BITS // elem_bits
    frag_loads = frag_elems // frag_load_elems
    frag_k_stride = 2 * frag_load_elems
    acc_elems = mma_m * mma_n // WAVE_SIZE
    waves = m_waves * n_waves
    threads = waves * WAVE_SIZE
    a_pitch = block_k + lds_pad
    a_stage_size = block_m * a_pitch
    a_tile_stride = (a_pitch, 1)
    if b_k_contiguous:
        b_pitch = block_k + lds_pad
        b_stage_size = block_n * b_pitch
        b_tile_stride = (1, b_pitch)
    else:
        b_pitch = block_n + lds_pad
        b_stage_size = block_k * b_pitch
        b_tile_stride = (b_pitch, 1)
    c_pitch = block_n + (STORE_VEC_BITS // out_bits if interleave else 0)
    c_slots = block_m * c_pitch * out_bits // elem_bits
    shared_elements = max(stages * (a_stage_size + b_stage_size), c_slots)
    m_steps, n_steps = (block_m // (m_waves * mma_m), block_n // (n_waves * mma_n))
    half_m_steps, half_n_steps = (m_steps // 2, n_steps // 2)
    _validate_interleaved_tile(
        block_m,
        block_n,
        m_waves,
        n_waves,
        mma_m,
        mma_n,
        mma_k,
        elem_bits,
        b_k_contiguous,
        interleave,
    )

    @fx.struct
    class SharedStorage:
        data: fx.Array[elem_dtype, shared_elements, 16]

    @flyc.kernel
    def kernel(
        a: fx.Pointer,
        b: fx.Pointer,
        out: fx.Pointer,
        bias: fx.Pointer,
        workspace: fx.Pointer,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        a_leading_stride: fx.Int32,
        b_leading_stride: fx.Int32,
        c_leading_stride: fx.Int32,
        out2: fx.Pointer,
        c2_leading_stride: fx.Int32,
        swiglu_col: fx.Int32,
    ):
        rocdl.disable_xdl_arb_stall()
        tid = fx.thread_idx.x
        wave = rocdl.wave_id()
        lane = tid % WAVE_SIZE
        block_id = fx.block_idx.x
        m_blocks = (m + block_m - 1) // block_m
        n_blocks = (n + block_n - 1) // block_n
        block_swizzle = BlockSwizzle(
            NUM_XCDS=NUM_XCDS, NUM_PIDS_THRESHOLD=NUM_PIDS_THRESHOLD, GROUP_M=group_m
        )
        block_row, block_col = block_swizzle.swizzle(m_blocks, n_blocks, block_id)
        row_start, col_start = (block_row * block_m, block_col * block_n)
        wave_row = wave // n_waves * (block_m // m_waves)
        wave_col = wave % n_waves * (block_n // n_waves)
        storage = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        shared_a = storage.data.ptr
        shared_b = shared_a + stages * a_stage_size
        shared_out = shared_a

        def tdm_operand(
            global_pointer,
            global_shape,
            global_stride,
            tile_shape,
            tile_stride,
            store=False,
        ):
            global_view = fx.make_view(
                global_pointer, fx.make_layout(global_shape, global_stride)
            )
            atom, coords = rocdl.cdna5.make_tiled_tdm_atom(
                rocdl.TensorStore() if store else rocdl.TensorLoad(),
                global_view,
                fx.make_layout(tile_shape, tile_stride),
                tile_shape,
                num_warps=waves,
            )
            return (atom, fx.zipped_divide(coords, tile_shape))

        a_global_stride = (a_leading_stride, 1)
        if const_expr(b_k_contiguous):
            b_global_stride = (1, b_leading_stride)
        else:
            b_global_stride = (b_leading_stride, 1)
        atom_a, coords_a = tdm_operand(
            a, (m, k), a_global_stride, (block_m, block_k), a_tile_stride
        )
        atom_b, coords_b = tdm_operand(
            b, (k, n), b_global_stride, (block_k, block_n), b_tile_stride
        )

        def copy_operand(
            atom,
            shared_pointer,
            tile_shape,
            tile_stride,
            stage_size,
            dst_stage,
            src_stage,
            coord,
        ):
            shared_view = fx.make_view(
                shared_pointer,
                fx.make_layout((tile_shape, stages), (tile_stride, stage_size)),
            )
            dst, src = rocdl.cdna5.tdm_partition(
                atom, wave, fx.make_layout(waves, 1), shared_view, coord
            )
            fx.copy(atom, src[None, src_stage], dst[None, dst_stage])

        def copy_tile(dst_stage, src_stage):
            copy_operand(
                atom_b,
                shared_b,
                (block_k, block_n),
                b_tile_stride,
                b_stage_size,
                dst_stage,
                src_stage,
                coords_b[None, (None, block_col)],
            )
            copy_operand(
                atom_a,
                shared_a,
                (block_m, block_k),
                a_tile_stride,
                a_stage_size,
                dst_stage,
                src_stage,
                coords_a[None, (block_row, None)],
            )
            rocdl.sched_barrier(0)

        def wait_tile(pending_stages):
            tdm_ops.tensor_wait(pending_stages * 2)
            fx.gpu.barrier()

        mma = fx.make_mma_atom(rocdl.WMMA(mma_m, mma_n, mma_k, elem_dtype, fx.Float32))
        accumulators = [
            fx.make_rmem_tensor(acc_elems, fx.Float32)
            for _ in range_constexpr(m_steps * n_steps)
        ]
        for acc in accumulators:
            acc.store(fx.full(acc_elems, 0.0, fx.Float32))

        def load_fragment(
            shared_pointer, stage_size, stage, row, column, k_contiguous=True
        ):
            lane_k = lane // 16 * frag_load_elems

            def fragment_k_offset(i):
                return (
                    lane_k + i // frag_load_elems * frag_k_stride + i % frag_load_elems
                )

            if const_expr(k_contiguous):
                base = (
                    stage * stage_size
                    + (row + lane % 16) * (block_k + lds_pad)
                    + column
                )
                chunks = [
                    fx.ptr_load(
                        shared_pointer
                        + base
                        + fragment_k_offset(group * frag_load_elems),
                        result_type=T.vec(frag_load_elems, elem_dtype.ir_type),
                    )
                    for group in range_constexpr(frag_loads)
                ]
                values = fx.Vector.from_elements(
                    [
                        chunks[i // frag_load_elems][i % frag_load_elems]
                        for i in range_constexpr(frag_elems)
                    ]
                )
            else:
                base = stage * stage_size + row + lane % 16
                values = fx.Vector.from_elements(
                    [
                        fx.ptr_load(
                            shared_pointer
                            + base
                            + (column + fragment_k_offset(i)) * b_pitch
                        )
                        for i in range_constexpr(frag_elems)
                    ]
                )
            fragment = fx.make_rmem_tensor(frag_elems, elem_dtype)
            fragment.store(values)
            return fragment

        def compute_tile(stage):
            for ki in range_constexpr(block_k // mma_k):
                b_fragments = [
                    load_fragment(
                        shared_b,
                        b_stage_size,
                        stage,
                        wave_col + ni * mma_n,
                        ki * mma_k,
                        k_contiguous=b_k_contiguous,
                    )
                    for ni in range_constexpr(n_steps)
                ]
                for mi in range_constexpr(m_steps):
                    a_fragment = load_fragment(
                        shared_a, a_stage_size, stage, wave_row + mi * mma_m, ki * mma_k
                    )
                    for ni in range_constexpr(n_steps):
                        acc = accumulators[mi * n_steps + ni]
                        fx.gemm(mma, acc, a_fragment, b_fragments[ni], acc)

        k_rank = fx.block_idx.y
        k_tiles = k // split_k // block_k
        k_tile_base = k_rank * k_tiles
        if const_expr(interleave):
            fragment_words = frag_elems * elem_bits // 32
            quadrant_steps = half_m_steps * half_n_steps
            wmma_k_steps = block_k // mma_k
            load_atom = fx.make_copy_atom(
                fx.UniversalCopy(FRAGMENT_LOAD_BITS), fx.Int32
            )
            load_layout = fx.make_layout(FRAGMENT_LOAD_BITS // 32, 1)
            aligned_lds_type = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=16,
            )

            def fragment_pointer(operand, stage, k_step):
                if const_expr(operand == "a"):
                    pointer, stage_size, wave_start, pitch = (
                        shared_a,
                        a_stage_size,
                        wave_row,
                        a_pitch,
                    )
                else:
                    pointer, stage_size, wave_start, pitch = (
                        shared_b,
                        b_stage_size,
                        wave_col,
                        b_pitch,
                    )
                pointer = (
                    pointer
                    + stage * stage_size
                    + (wave_start + lane % 16) * pitch
                    + k_step * mma_k
                    + lane // 16 * frag_load_elems
                )
                return (pointer, mma_m * pitch)

            def load_fragment_part(pointer, element_offset):
                address = fx.Int32(fx.ptrtoint(pointer)) + fx.Int32(element_offset) * (
                    elem_bits // 8
                )
                source = fx.inttoptr(aligned_lds_type, address)
                values = fx.make_rmem_tensor(load_layout, fx.Int32)
                fx.copy(load_atom, fx.make_view(source, load_layout), values)
                return values.load()

            def join_fragment_parts(parts):
                values = parts[0].shuffle(parts[1], list(range(8)))
                if const_expr(frag_loads == 4):
                    values = values.shuffle(
                        parts[2].shuffle(parts[3], list(range(8))), list(range(16))
                    )
                return values

            def load_packed_fragment(pointer, element_offset):
                return join_fragment_parts(
                    [
                        load_fragment_part(
                            pointer, element_offset + part * frag_k_stride
                        )
                        for part in range_constexpr(frag_loads)
                    ]
                )

            a_first_half = [
                fx.make_rmem_tensor(fragment_words, fx.Int32)
                for _ in range_constexpr(half_m_steps)
            ]
            b_first_half = [
                fx.make_rmem_tensor(fragment_words, fx.Int32)
                for _ in range_constexpr(half_n_steps)
            ]

            def first_half_loads(stage, k_step, parity):
                a_pointer, a_row_stride = fragment_pointer("a", stage, k_step)
                b_pointer, b_row_stride = fragment_pointer("b", stage, k_step)
                a_loads = [
                    lambda index=index: a_first_half[index].store(
                        load_packed_fragment(a_pointer, index * a_row_stride)
                    )
                    for index in range_constexpr(half_m_steps)
                ]
                b_loads = [
                    lambda index=index: b_first_half[index].store(
                        load_packed_fragment(b_pointer, index * b_row_stride)
                    )
                    for index in range_constexpr(half_n_steps)
                ]
                return (a_loads, b_loads) if parity == 0 else (b_loads, a_loads)

            def second_half_loads(operand, stage, k_step):
                count = half_m_steps if operand == "a" else half_n_steps
                pointer, row_stride = fragment_pointer(operand, stage, k_step)
                fragments = [None] * count
                parts = [[] for _ in range_constexpr(count)]

                def load_part(index, part):
                    parts[index].append(
                        load_fragment_part(
                            pointer, (count + index) * row_stride + part * frag_k_stride
                        )
                    )
                    if const_expr(part == frag_loads - 1):
                        fragment = fx.make_rmem_tensor(fragment_words, fx.Int32)
                        fragment.store(join_fragment_parts(parts[index]))
                        fragments[index] = fragment

                loads = {
                    index * frag_loads
                    + part: lambda index=index, part=part: load_part(index, part)
                    for index in range(count)
                    for part in range(frag_loads)
                }
                return (loads, fragments)

            def compute_quadrant(
                m_step_start,
                n_step_start,
                a_fragments,
                b_fragments,
                loads,
                n_fast,
                before=None,
            ):
                if const_expr(before is not None):
                    before()
                for step in range_constexpr(quadrant_steps):
                    if const_expr(n_fast):
                        m_index, n_index = (step // half_n_steps, step % half_n_steps)
                    else:
                        m_index, n_index = (step % half_m_steps, step // half_m_steps)
                    acc = accumulators[
                        (m_step_start + m_index) * n_steps + n_step_start + n_index
                    ]
                    fx.gemm(mma, acc, b_fragments[n_index], a_fragments[m_index], acc)
                    if const_expr(step in loads):
                        loads[step]()
                    if const_expr(step == max(loads, default=-1)):
                        for _ in range_constexpr(len(loads)):
                            rocdl.sched_mfma(1)
                            rocdl.sched_dsrd(frag_loads // 2)
                        rocdl.sched_barrier(0)

            def compute_interleaved_tile(
                k_tile, has_next_tile, parity, read_stage=None
            ):
                read_stage = k_tile % stages if read_stage is None else read_stage
                for k_step in range_constexpr(wmma_k_steps):
                    at_boundary = k_step == wmma_k_steps - 1
                    next_stage = (
                        (1 - read_stage if stages == 2 else (k_tile + 1) % stages)
                        if at_boundary
                        else read_stage
                    )
                    next_k_step = 0 if at_boundary else k_step + 1

                    def signal_next_stage(at_boundary=at_boundary):
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_dscnt(0)
                        if const_expr(at_boundary and has_next_tile):
                            tdm_ops.tensor_wait(2 * (stages - 2))
                            rocdl.s_barrier_signal(-1)
                        rocdl.sched_barrier(0)

                    def refill_stage(at_boundary=at_boundary):
                        if const_expr(at_boundary and has_next_tile):
                            rocdl.s_barrier_wait(-1)
                            copy_tile(
                                read_stage,
                                fx.min(k_tile_base + k_tile + stages, last_tile),
                            )
                        rocdl.sched_barrier(0)

                    has_next_step = not at_boundary or has_next_tile
                    early_loads, late_loads = (
                        first_half_loads(next_stage, next_k_step, parity)
                        if has_next_step
                        else ([], [])
                    )
                    refill_step = quadrant_steps // 4
                    early_load_slots = quadrant_steps - refill_step
                    third_quadrant_loads = {refill_step - 1: refill_stage}
                    third_quadrant_loads.update(
                        {
                            refill_step + index: load
                            for index, load in enumerate(early_loads[:early_load_slots])
                        }
                    )
                    last_quadrant_loads = dict(
                        enumerate(early_loads[early_load_slots:])
                    )
                    last_quadrant_loads.update(
                        {
                            quadrant_steps - len(late_loads) + index: load
                            for index, load in enumerate(late_loads)
                        }
                    )
                    if parity == 0:
                        loads, b_second_half = second_half_loads(
                            "b", read_stage, k_step
                        )
                        compute_quadrant(0, 0, a_first_half, b_first_half, loads, False)
                        loads, a_second_half = second_half_loads(
                            "a", read_stage, k_step
                        )
                        compute_quadrant(
                            0, half_n_steps, a_first_half, b_second_half, loads, False
                        )
                        compute_quadrant(
                            half_m_steps,
                            half_n_steps,
                            a_second_half,
                            b_second_half,
                            third_quadrant_loads,
                            True,
                            signal_next_stage,
                        )
                        compute_quadrant(
                            half_m_steps,
                            0,
                            a_second_half,
                            b_first_half,
                            last_quadrant_loads,
                            True,
                        )
                    else:
                        loads, a_second_half = second_half_loads(
                            "a", read_stage, k_step
                        )
                        compute_quadrant(0, 0, a_first_half, b_first_half, loads, True)
                        loads, b_second_half = second_half_loads(
                            "b", read_stage, k_step
                        )
                        compute_quadrant(
                            half_m_steps, 0, a_second_half, b_first_half, loads, True
                        )
                        compute_quadrant(
                            half_m_steps,
                            half_n_steps,
                            a_second_half,
                            b_second_half,
                            third_quadrant_loads,
                            False,
                            signal_next_stage,
                        )
                        compute_quadrant(
                            0,
                            half_n_steps,
                            a_first_half,
                            b_second_half,
                            last_quadrant_loads,
                            False,
                        )

            last_tile = k_tile_base + k_tiles - 1
            for stage in range_constexpr(stages):
                copy_tile(fx.Int32(stage), fx.min(k_tile_base + stage, last_tile))
            tdm_ops.tensor_wait(2 * (stages - 1))
            fx.gpu.barrier()
            for loads in first_half_loads(fx.Int32(0), 0, 0):
                for load in loads:
                    load()

            def run_interleaved(parity):
                for pair in range((k_tiles - 1) // 2):
                    for step in range_constexpr(2):
                        compute_interleaved_tile(
                            pair * 2 + step, True, parity, step if stages == 2 else None
                        )
                for remaining in range((k_tiles - 1) % 2):
                    compute_interleaved_tile(k_tiles - 2, True, parity)
                compute_interleaved_tile(k_tiles - 1, False, parity)

            # A uniform scalar branch is required by the two wave schedules;
            # the pinned typed numeric surface has no readfirstlane method.
            wave_parity = fx.Int32(rocdl.readfirstlane(T.i32, wave % 2))
            if wave_parity == 0:
                run_interleaved(0)
            else:
                run_interleaved(1)
            tdm_ops.tensor_wait(0)
        else:
            for stage in range_constexpr(stages - 1):
                copy_tile(stage, k_tile_base + fx.Int32(stage))
            main_tiles = k_tiles - (stages - 1)
            current_stage = fx.Int32(0)
            for pair in range(main_tiles // 2):
                for step in range_constexpr(2):
                    read_stage = step if stages == 2 else current_stage
                    wait_tile(stages - 2)
                    copy_tile(
                        (read_stage + stages - 1) % stages,
                        k_tile_base + pair * 2 + step + stages - 1,
                    )
                    compute_tile(read_stage)
                    current_stage = (current_stage + 1) % stages
            for remaining in range(main_tiles % 2):
                wait_tile(stages - 2)
                copy_tile(
                    (current_stage + stages - 1) % stages,
                    k_tile_base + main_tiles + stages - 2,
                )
                compute_tile(current_stage)
                current_stage = (current_stage + 1) % stages
            for tail in range_constexpr(stages - 1):
                wait_tile(stages - 2 - tail)
                compute_tile(current_stage)
                current_stage = (current_stage + 1) % stages

        def finish_tile():
            # Only split1 or rank0 reaches the epilogue. Round the fully
            # reduced product once, then add bias in output-dtype semantics.
            fx.gpu.barrier()
            if const_expr(interleave):
                if const_expr(has_bias):
                    bias_fragments = [
                        fx.Vector.from_elements(
                            [
                                fx.ptr_load(
                                    bias
                                    + fx.min(
                                        col_start
                                        + wave_col
                                        + ni * mma_n
                                        + lane // 16 * acc_elems
                                        + i,
                                        n - 1,
                                    ),
                                    result_type=out_dtype.ir_type,
                                )
                                for i in range_constexpr(acc_elems)
                            ]
                        )
                        for ni in range_constexpr(n_steps)
                    ]

                def stage_plain_outputs():
                    for mi in range_constexpr(m_steps):
                        for ni in range_constexpr(n_steps):
                            row = wave_row + mi * mma_m + lane % 16
                            col = wave_col + ni * mma_n + lane // 16 * acc_elems
                            values = accumulators[mi * n_steps + ni].load()
                            values = values.to(out_dtype)
                            if const_expr(has_bias):
                                values = (
                                    values.to(fx.Float32)
                                    + bias_fragments[ni].to(fx.Float32)
                                ).to(out_dtype)
                            fx.make_view(
                                shared_out + row * c_pitch + col,
                                fx.make_layout(acc_elems, 1),
                            ).store(values)

                def stage_swiglu_outputs():
                    pairs = acc_elems // 2
                    for mi in range_constexpr(m_steps):
                        for ni in range_constexpr(n_steps):
                            row = wave_row + mi * mma_m + lane % 16
                            col = (wave_col + ni * mma_n) // 2 + lane // 16 * pairs
                            # Round to the output dtype first: the unfused reference
                            # applies SwiGLU to the rounded projection.
                            values = (
                                accumulators[mi * n_steps + ni]
                                .load()
                                .to(out_dtype)
                                .to(fx.Float32)
                            )
                            activated = silu_mul_batch(
                                [values[2 * i] for i in range_constexpr(pairs)],
                                [values[2 * i + 1] for i in range_constexpr(pairs)],
                            )
                            fx.make_view(
                                shared_out + row * c_pitch + col,
                                fx.make_layout(pairs, 1),
                            ).store(
                                fx.Vector.from_elements(activated, fx.Float32).to(
                                    out_dtype
                                )
                            )

                if const_expr(swiglu):
                    if col_start >= swiglu_col:
                        stage_swiglu_outputs()
                    else:
                        stage_plain_outputs()
                else:
                    stage_plain_outputs()
            else:
                for mi in range_constexpr(m_steps):
                    for ni in range_constexpr(n_steps):
                        row = wave_row + mi * mma_m + lane // 16 * acc_elems
                        col = wave_col + ni * mma_n + lane % 16
                        values = accumulators[mi * n_steps + ni].load()
                        values = values.to(out_dtype)
                        for i in range_constexpr(acc_elems):
                            fx.ptr_store(
                                values[i], shared_out + (row + i) * block_n + col
                            )
            fx.gpu.barrier()

            def commit_output(values, row, col):
                destination = (
                    out
                    + fx.Int64(row_start + row) * fx.Int64(c_leading_stride)
                    + col_start
                    + col
                )
                if row_start + block_m <= m and col_start + block_n <= n:
                    output_values = values.to(out_dtype)
                    if const_expr(has_bias):
                        bias_values = fx.ptr_load(
                            bias + col_start + col,
                            result_type=T.vec(out_vec_elems, out_dtype.ir_type),
                        )
                        output_values = (
                            output_values.to(fx.Float32) + bias_values.to(fx.Float32)
                        ).to(out_dtype)
                    fx.make_view(destination, fx.make_layout(out_vec_elems, 1)).store(
                        output_values
                    )
                else:
                    for element in range_constexpr(out_vec_elems):
                        if row_start + row < m and col_start + col + element < n:
                            value = values[element]
                            value = value.to(out_dtype)
                            if const_expr(has_bias):
                                bias_value = fx.ptr_load(
                                    bias + col_start + col + element,
                                    result_type=out_dtype.ir_type,
                                )
                                value = (
                                    value.to(fx.Float32) + bias_value.to(fx.Float32)
                                ).to(out_dtype)
                            fx.ptr_store(value, destination + element)

            tile_elems = block_m * block_n
            if const_expr(interleave):
                c_tile = (block_m, c_pitch)

                def store_tile(destination, columns, leading_stride):
                    atom_c, coords_c = tdm_operand(
                        destination,
                        (fx.max(0, fx.min(block_m, m - row_start)), columns),
                        (leading_stride, 1),
                        c_tile,
                        (c_pitch, 1),
                        store=True,
                    )
                    shared_c = fx.make_view(
                        shared_out,
                        fx.make_layout((c_tile, 1), ((c_pitch, 1), block_m * c_pitch)),
                    )
                    src, dst = rocdl.cdna5.tdm_partition(
                        atom_c,
                        wave,
                        fx.make_layout(waves, 1),
                        shared_c,
                        coords_c[None, (0, None)],
                    )
                    fx.copy(atom_c, src[None, 0], dst[None, 0])

                tile_columns = fx.max(0, fx.min(block_n, n - col_start))
                plain_destination = (
                    out + fx.Int64(row_start) * fx.Int64(c_leading_stride) + col_start
                )
                if const_expr(swiglu):
                    if col_start >= swiglu_col:
                        store_tile(
                            out2
                            + fx.Int64(row_start) * fx.Int64(c2_leading_stride)
                            + (col_start - swiglu_col) // 2,
                            tile_columns // 2,
                            c2_leading_stride,
                        )
                    else:
                        store_tile(plain_destination, tile_columns, c_leading_stride)
                else:
                    store_tile(plain_destination, tile_columns, c_leading_stride)
                tdm_ops.tensor_wait(0)
            else:
                for i in range_constexpr(tile_elems // (threads * out_vec_elems)):
                    offset = (i * threads + tid) * out_vec_elems
                    row, col = (offset // block_n, offset % block_n)
                    values = fx.ptr_load(
                        shared_out + row * c_pitch + col,
                        result_type=T.vec(out_vec_elems, out_dtype.ir_type),
                    )
                    commit_output(values, row, col)

        if const_expr(split_k == 1):
            finish_tile()
        else:
            tile_elems = block_m * block_n
            tile_base = fx.Int64(block_id) * (split_k * tile_elems)
            # Each tile has disjoint FP32 planes in accumulator/lane order.
            # Device-scope vector loads/stores publish partials across CTAs.
            # The per-tile V# bound keeps workspace addressing within 32 bits;
            # tile_base is computed in 64 bits.
            ws = rocdl.make_buffer_tensor(
                fx.make_view(
                    workspace + tile_base, fx.make_layout(split_k * tile_elems, 1)
                ),
                max_size=False,
                num_records_bytes=split_k * tile_elems * 4,
            )
            ws_atom = fx.make_copy_atom(rocdl.BufferCopy128b(CPOL_DEV), fx.Float32)
            vec4_layout = fx.make_layout(4, 1)

            def store_partial(ai):
                values = accumulators[ai].load()
                offset = k_rank * tile_elems + (ai * threads + tid) * acc_elems
                for half in range_constexpr(acc_elems // 4):
                    frag = fx.make_rmem_tensor(vec4_layout, fx.Float32)
                    frag.store(
                        fx.Vector.from_elements(
                            [values[half * 4 + e] for e in range_constexpr(4)]
                        )
                    )
                    dst = fx.make_view(fx.get_iter(ws) + offset + half * 4, vec4_layout)
                    fx.copy(ws_atom, frag, dst)

            def load_partial(ai, part, half):
                offset = part * tile_elems + (ai * threads + tid) * acc_elems + half * 4
                frag = fx.make_rmem_tensor(vec4_layout, fx.Float32)
                src = fx.make_view(fx.get_iter(ws) + offset, vec4_layout)
                fx.copy(ws_atom, src, frag)
                return frag

            for ai in range_constexpr(m_steps * n_steps):
                store_partial(ai)
            # Raw op: FlyDSL has no stable call for s_wait_storecnt, the wait
            # that retires this wave's outstanding stores. The partials are
            # stored with device scope (CPOL_DEV), so a retired store is
            # visible to every CTA and no agent-scope fence is needed: each
            # wave retires its own stores, then the one-signal cluster barrier
            # lets rank 0 issue its loads (as in pa_decode/op_merge.py).
            rocdl.s_wait_storecnt(0)
            cluster_barrier()
            if k_rank == 0:
                for ai in range_constexpr(m_steps * n_steps):
                    frags = [
                        load_partial(ai, part, half)
                        for half in range_constexpr(acc_elems // 4)
                        for part in range_constexpr(split_k)
                    ]
                    values = []
                    for half in range_constexpr(acc_elems // 4):
                        total = frags[half * split_k].load()
                        for part in range_constexpr(1, split_k):
                            total = total + frags[half * split_k + part].load()
                        for e in range_constexpr(4):
                            values.append(total[e])
                    accumulators[ai].store(fx.Vector.from_elements(values))
                finish_tile()

    @flyc.jit
    def launch(
        a: fx.Pointer,
        b: fx.Pointer,
        out: fx.Pointer,
        bias: fx.Pointer,
        workspace: fx.Pointer,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        a_leading_stride: fx.Int32,
        b_leading_stride: fx.Int32,
        c_leading_stride: fx.Int32,
        out2: fx.Pointer,
        c2_leading_stride: fx.Int32,
        swiglu_col: fx.Int32,
        stream: fx.Stream,
    ):
        mn_tiles = (m + block_m - 1) // block_m * ((n + block_n - 1) // block_n)
        if split_k == 1:
            kernel(
                a,
                b,
                out,
                bias,
                workspace,
                m,
                n,
                k,
                a_leading_stride,
                b_leading_stride,
                c_leading_stride,
                out2,
                c2_leading_stride,
                swiglu_col,
            ).launch(grid=(mn_tiles, 1, 1), block=(threads, 1, 1), stream=stream)
        else:
            kernel(
                a,
                b,
                out,
                bias,
                workspace,
                m,
                n,
                k,
                a_leading_stride,
                b_leading_stride,
                c_leading_stride,
                out2,
                c2_leading_stride,
                swiglu_col,
                value_attrs={"rocdl.cluster_dims": f"1,{split_k},1"},
            ).launch(
                grid=(mn_tiles, split_k, 1),
                block=(threads, 1, 1),
                stream=stream,
                cluster=(1, split_k, 1),
            )

    kernel._func.__name__ = make_gemm_a16w16_gfx1250_kernel_name(
        dtype_id,
        block_m,
        block_n,
        block_k,
        stages,
        m_waves,
        n_waves,
        group_m,
        has_bias,
        b_k_contiguous,
        mma_m,
        mma_n,
        mma_k,
        split_k,
        interleave,
        swiglu,
    )
    if interleave:
        launch.compile_hints["llvm_options"] = {
            "amdgpu-expert-scheduling-mode": True,
            "amdgpu-sched-strategy": "coexec",
            "enable-post-misched": True,
            "amdgpu-barrier-signal-wait-latency": 32,
        }
    return launch


# TDM ring GEMM: Y[M,N] = X[M,K] @ W[N,K]^T for BF16 inputs that are contiguous along K, BF16 or FP32 output.
# With add_residual Y += X @ W^T for a BF16 Y, added in FP32 before the only rounding.
#
# One workgroup of 2x2 waves owns a CU and works through its tiles without a break. The TDM ring runs on
# into the next tile, a finished tile is stored during the next one, and a cluster_m x cluster_n workgroup
# cluster shares every tensor load (multicast). The schedule counts WMMAs, so that loads, barriers and
# stores fall between them and the matrix unit does not wait.
#
# Raw LLVM, SCF and ROCDL ops are used where the FlyDSL surface has no equal. Measured on 256x224 tiles:
# - llvm.fake.use, llvm.arithmetic.fence: keep a register alive or separate without an instruction. Inline
#   asm only takes v0-v255 here and gave 101 spills (92 us instead of 65 us for N=7168, K=1536, M=8192).
# - raw_ptr_buffer_store with the row offset in the instruction: a new soffset for every store waits about
#   60 clocks for the address translation of the last one.
# - scf.for / scf.if with results: the values of a loop turn are lists whose length depends on the tile.
RING_CUS = 256
RING_K = 128  # K extent of a ring slot
RING_STEPS = RING_K // 32  # WMMA K steps per slot
RING_PITCH = (
    RING_K * 2 + 16
)  # the 16 B pad keeps the rows of a fragment on different banks
RING_STRIP = 16  # M tiles of a strip of the tile order
# Options of a ring plan. wave: wave scheduling mode 1. single: every workgroup has one tile, the caller checks that.
# edge: the 256-row windows of neighbours overlap by 16 rows, a wave computes 7 block rows and 4 blocks of the shared
# ones. edge4: the same for the four windows of a cluster alone, 976 rows, and 5 of the shared blocks. strip32: strips of 32 M tiles. nt: non-temporal stores, they leave the L2 to the inputs. early: the stores of
# the last tile go out as soon as their data is there.
RING_OPTS = frozenset(("wave", "single", "edge", "edge4", "strip32", "nt", "early", "grouped_lds"))
EDGE4_ROWS = 4 * 240 + 16
# edge4, for (cx, wm): the first shared block, counted over both ends of the window, and the count, both waves together
EDGE4_BLOCKS = ((0, 10), (10, 10), (6, 8), (14, 7), (7, 10), (17, 7), (10, 10), (20, 8))
# and for (cx, wm, wn) the 7 columns of the wave as hex digits, the ones of its shared blocks first
EDGE4_COLUMNS = (
    *(0x01234AB, 0x56789CD, 0xAB01267, 0xCD34589, 0x6789012, 0xABCD345),
    *(0x0123789, 0x456ABCD, 0x789AB34, 0xCD01256, 0x3456012, 0x789ABCD),
    *(0xAB01267, 0xCD34589, 0x6789012, 0xABCD345),
)
RING_SLOTS = 7  # most slots of a tile: tensor loads are bound by requests in flight
RING_LDS = 320 * 1024
RING_SETTLE = 10  # WMMAs between LDS work and the barrier signal that makes it visible
RING_DROP = 0xE0000000 - (1 << 32)  # i32 offset past every output: the store is dropped
GATED_STEPS = 20  # of _gated_activation
GATED_PACE = 5  # of them after a WMMA
LINE_PITCH = 144  # scratch row of a multi-output kernel: a 128-byte line and the pad
WG_BARRIER = -1
CLUSTER_BARRIER = -3


class TdmRingPlan:
    """Compile-time layout and schedule. Positions count the WMMAs of a stage (one ring slot)."""

    def __init__(
        self,
        n,
        k,
        tile_m,
        tile_n,
        cluster_m,
        cluster_n,
        y_bytes,
        residual,
        ldy,
        multi_out=False,
        opts=(),
        gated=False,
    ):
        self.n, self.tm, self.tn = n, tile_m, tile_n
        self.opts = opts = frozenset(opts)
        if not opts <= RING_OPTS:
            raise ValueError(f"unknown ring options {sorted(opts - RING_OPTS)}")
        self.single, self.edge, self.early_stores = (
            o in opts for o in ("single", "edge", "early")
        )
        self.edge4 = "edge4" in opts
        if self.edge4 and (self.edge or gated):
            raise ValueError("edge4 is instead of edge, and splits pairs of columns")
        self.edge |= self.edge4
        if self.edge and (
            (tile_m, tile_n, cluster_m, cluster_n) != (256, 224, 4, 4)
            or self.single
            or residual
            or y_bytes != 2
        ):
            raise ValueError(
                "overlapping rows need BF16 output and the 256x224 tile in a 4x4 cluster"
            )
        if self.early_stores and (multi_out or residual):
            raise ValueError("early stores need a plain output")
        if gated and (residual or y_bytes != 2 or multi_out or n % 32):
            raise ValueError(
                "a gated output is BF16 and takes pairs of 16 gate and 16 up columns"
            )
        self.strip = 32 if "strip32" in opts else RING_STRIP
        self.residual, self.row_bytes, self.gated = residual, ldy * y_bytes, gated
        # Output bytes of a column of W: a gate and an up column make one output column
        self.yb = y_bytes // 2 if gated else y_bytes
        self.ob = 4 if residual else y_bytes  # element size in the scratch
        self.cm, self.cn, self.cs = cluster_m, cluster_n, cluster_m * cluster_n
        self.mr, self.nr = tile_m // 32, tile_n // 32  # 16x16 blocks of a wave
        self.nw = nw = (
            self.mr * self.nr - (3 - self.edge4) * self.edge
        )  # WMMAs per K step
        self.nf = self.mr + self.nr + self.edge  # fragments per K step
        self.ks = k // RING_K  # stages of a tile
        self.slot = (tile_m + tile_n) * RING_PITCH
        # Output path of a block row (16 rows): LDS scratch, then stores of `rps` rows x `seg` 16-byte segments.
        # If the half tile of a wave does not end on a 128-byte line, the two waves of a row share the scratch and
        # each of them stores 8 whole rows of the tile: lines that are written in parts cost energy (3% of the time).
        self.pieces = self.nr * self.ob // 2
        split_lines = (
            y_bytes == 2 and self.nr % (8 if gated else 4) != 0 and self.nr < 8
        )
        for waves in (2, 1) if split_lines else (1,):
            self.shared = waves == 2
            self.pitch = waves * self.nr * 16 * self.ob + 16
            self.seg = waves * self.nr * self.yb
            self.rps = 1 << max(1, 32 // self.seg).bit_length() - 1
            self.nst = 16 // waves // self.rps
            block_bytes = 64 // waves * self.pitch  # of a block row of all waves
            self.slots = min((RING_LDS - block_bytes) // self.slot, RING_SLOTS)
            # block rows that the scratch holds; with only one, a shared scratch needs a stage per row
            self.q = min(4, self.mr, (RING_LDS - self.slots * self.slot) // block_bytes)
            if self.q > 1 or self.ks > 4 * self.mr:
                break
        if gated and not self.shared and self.nr % 2:
            raise ValueError("a gate and its up columns must be in one scratch row")
        if multi_out:
            # A finished tile goes from the registers through 16 rows of one line per wave: no store plan
            self.shared, self.q, block_bytes = False, 1, 64 * LINE_PITCH
            self.slots = min((RING_LDS - block_bytes) // self.slot, RING_SLOTS)
        self.lds = self.slots * self.slot + self.q * block_bytes
        self.nld = nld = self.nf  # load slots per K step, two 16-byte loads each
        ok = (
            self.slots > 1
            and self.ks >= self.slots
            and {cluster_m, cluster_n} <= {1, 2, 4}
        )
        ok &= multi_out or self.seg <= 32
        if not ok or k % RING_K or n * y_bytes % 16 or (residual and y_bytes != 2):
            raise ValueError(
                f"TDM ring GEMM does not support N={n} K={k} {tile_m=} {tile_n=}"
            )

        # syn1/syn2: cluster signal/wait. sig1/w1: this slot is free, refill it. sig2/w2: the next slot has arrived.
        # ld2: its fragment loads start. The cluster pair must not enclose a workgroup barrier (hang).
        base, stage = (RING_STEPS - 2) * nw, RING_STEPS * nw
        self.early = self.slots > 2
        self.open = (
            self.slots - 1 - self.early
        )  # tensor loads that may be on their way at w2
        self.syn1, self.syn2 = min(6, nw - 2), base - 4
        self.settle = RING_SETTLE
        if self.early:
            # Small tiles: load two K steps ahead and check the next slot before this one is freed
            self.depth = 2
            self.sync = 2 if nw >= 24 else self.slots  # slots between two cluster syncs
            if nw >= 8:
                self.l0, latency = nw // 4, 12
                self.ld2 = stage - 2 * nw + self.l0
                self.w2, self.sig2 = self.ld2 - 1, self.ld2 - 5
                self.sig1 = max(base - nw + self.l0 + nld - 1 + latency, self.w2 + 1)
                self.w1 = min(self.sig1 + 4, stage - 1)
                self.syn2 = min(self.syn2, self.sig2 - 2)
            else:
                # Compact small-tile schedule (nw in 2..7, e.g., 64x64, 128x32, 64x32)
                self.l0 = 0
                latency = max(1, nw // 2)
                self.settle = min(RING_SETTLE, max(1, nw // 2))
                self.ld2 = stage - 2 * nw
                self.w2 = self.ld2 - 1
                self.sig2 = max(
                    self.w2 - max(1, min(3, nw - 1)), 2 if self.cs > 1 else 0
                )
                self.sig1 = min(max(self.w2 + 1, stage - 5), stage - 4)
                self.w1 = stage - 1
                self.syn1 = 0
                self.syn2 = max(1, self.sig2 - 1)
            order = (self.sig2, self.w2, self.sig1, self.sig1 + 2, self.w1)
        else:
            self.depth, self.l0, latency, self.sync = 1, 4, 16, 2
            self.sig1 = base + self.l0 + nld - 1 + latency
            self.w1 = self.sig1 + 8
            self.ld2 = max(self.w1 + 3, stage - self.nr - 19)
            self.w2 = self.ld2 - 1
            self.sig2 = max(self.w2 - 8, self.w1 + 1)
            order = (self.sig1, self.sig1 + 2, self.w1, self.sig2, self.w2)
        order = ((self.syn1, self.syn2) if self.cs > 1 else ()) + (*order, stage)
        fits = all(a < b for a, b in itertools.pairwise(order))
        fits &= (self.early and nw < 8) or (
            self.l0 + nld <= nw and (self.early or self.ld2 <= stage - nld)
        )
        # The stores of the previous tile, one buffer store per `pace` WMMAs; big tiles need the registers back sooner
        pace = 4 if nw >= 56 or self.edge else (2 if nw < 8 else 7)
        if self.edge4:
            pace = 3  # 4 spills registers
        # A gated tile of a long K leaves in a loop, one block row per ring turn: unrolled, the activations of a tile
        # do not fit the instruction cache together with the rest of the kernel
        self.stores, self.row_turns = {}, {}
        if fits and gated and not self.edge and not self.single:
            self.row_turns = self._row_plan(pace, latency + 2)
        elif fits and not multi_out:
            self.stores = self._store_plan(pace, latency + 2)
        last = max(self.stores, default=0)
        if not fits or last >= (self.ks - 1) * stage:
            raise ValueError(
                f"no TDM ring schedule for N={n} K={k} {tile_m=} {tile_n=}"
            )
        # stages of a tile: head (stores), loop of whole ring turns, tail (refills come from the next tile)
        self.rem = self.ks % self.slots
        self.tail = self.slots + self.rem
        turn = stage * self.slots
        self.head = min(-(-(last + 1) // turn) * self.slots, self.ks - self.tail)
        if self.row_turns:
            self.head = self.mr * self.slots
            if self.head > self.ks - self.tail:
                raise ValueError(
                    f"no TDM ring schedule for N={n} K={k} {tile_m=} {tile_n=}"
                )
        self.tail_stores = last >= self.head * stage
        self.turns = (self.ks - self.tail - self.head) // self.slots
        # The old values of Y are read in the first tail stage: early enough for the stores of a last tile
        self.y_loads, t = {}, (self.ks - self.tail) * stage + self.l0 + nld
        for step in itertools.product(range(self.mr), range(self.nst)):
            while self._busy(t, False):
                t += 1
            if residual:
                self.y_loads[t] = step
            t += 2
        if max(self.y_loads, default=0) >= (self.ks - 1) * stage:
            raise ValueError(
                f"no TDM ring schedule for N={n} K={k} {tile_m=} {tile_n=}"
            )
        self._last_plan(2 if nw > 16 else self.mr, pace, stores=not multi_out)
        self.late_y = {}
        if self.single:
            if residual:  # most of Y is read shortly before its stores
                self.y_loads = {t: v for t, v in self.y_loads.items() if v[0] < 2}
                for due, (kind, block, part) in self.last_stores.items():
                    if kind == "B" and block >= 2:
                        self.late_y.setdefault(max(0, due - 72), []).append(
                            (block, part)
                        )
            if self.head > self.slots:  # no previous tile, whose stores need a head
                self.turns += self.head // self.slots - 1
                self.head = self.slots

    def columns(self, a):
        """Blocks of block row `a` of a wave."""
        return 4 + self.edge4 if self.edge and a == 7 else self.nr

    def a_fragment(self, a, b):
        """Fragment of X for block (a, b); the edge row takes its two halves from both ends of the window."""
        return self.nr + a + int(self.edge and a == 7 and b >= 2)

    def first_load(self, sub):
        """WMMA of K step `sub` at which its fragment loads start."""
        if sub == RING_STEPS - 1 and not self.early:
            return self.ld2 - sub * self.nw
        return self.l0

    def _busy(self, t, lds):
        """WMMA `t` of a tile has loads, a barrier or a tensor load, or (LDS work) an LDS wait follows soon."""
        pos = t % (RING_STEPS * self.nw)
        first = self.first_load(pos // self.nw)
        sync_pos = (self.w1, self.sig2, self.w2) + (
            (self.syn1, self.syn2) if self.cs > 1 else ()
        )
        return (
            (self.nld < self.nw and first <= pos % self.nw < first + self.nld)
            or pos in sync_pos
            or (lds and self.sig1 - self.settle <= pos <= self.sig1)
        )

    def _visible(self, t):
        """First WMMA at which the other wave of a row may rely on the LDS work issued up to WMMA t."""
        if not self.shared:
            return t + 1
        stage = RING_STEPS * self.nw
        pairs = sorted(((self.sig1, self.w1), (self.sig2, self.w2)))
        for first in itertools.count(t // stage * stage, stage):
            for signal, wait in pairs:
                if first + signal >= t + self.settle:
                    return first + wait + 1

    def _store_plan(self, pace, latency, hold=10):
        """WMMA of the next tile -> steps (kind, block, index) that store a tile.

        S: piece to the scratch, L: segment from the scratch, B: buffer store, P: its register is free.
        """
        plan, used, free = {}, set(), {}
        end = self.ks * RING_STEPS * self.nw - 1

        def place(t, kind, block, i):
            while t in used or self._busy(t, kind in "SL"):
                t += 1
            used.add(t)
            plan.setdefault(t, []).append((kind, block, i))
            return t

        t_s, t_b = self.l0 + self.nld, 0
        for block in range(self.mr):
            t_s = max(t_s, free.get(block - self.q, 0))
            for i in range(self.pieces):
                t_s = place(t_s, "S", block, i) + 1
            t_l = self._visible(t_s - 1)
            for i in range(self.nst):
                t_l = place(max(t_l, t_b - latency - 3), "L", block, i) + 1
                t = max(t_b, t_l + latency)
                for part in range(GATED_STEPS // GATED_PACE if self.gated else 0):
                    t = place(t, "A", block, (i, part)) + 1
                t = place(t, "B", block, i)
                plan.setdefault(min(t + hold, end), []).append(("P", block, i))
                t_b = t + pace
            free[block] = self._visible(t_l - 1)
        return plan

    def _row_plan(self, pace, latency, hold=10):
        """WMMA of a ring turn -> steps as in _store_plan that store one block row of the last tile."""
        plan, used = {}, set()
        turn = self.slots * RING_STEPS * self.nw

        def place(t, kind, i):
            while t in used or self._busy(t, kind in "SL"):
                t += 1
            used.add(t)
            plan.setdefault(t, []).append((kind, 0, i))
            return t

        t = self.l0 + self.nld - 1
        for i in range(self.pieces):
            t = place(t + 1, "S", i)
        t_l = self._visible(t)
        t = 0
        for i in range(self.nst):
            t_l = place(t_l, "L", i) + 1
            t = max(t, t_l + latency)
            for part in range(GATED_STEPS // GATED_PACE):
                t = place(t, "A", (i, part)) + 1
            t = place(t, "B", i)
            plan.setdefault(min(t + hold, turn - 1), []).append(("P", 0, i))
            t_l = max(t_l, t - latency)
        if t >= turn or self._visible(t_l) > turn + self.l0 + self.nld:
            raise ValueError("a block row does not leave in one ring turn")
        return plan

    def _last_plan(self, rows, pace, latency=10, lead=40, stores=True):
        """Last stage of the last tile: `rows` block rows at a time run through all K steps, so that their
        stores overlap with the WMMAs of the other rows.

        order: WMMAs (row, column, K step). loads: WMMA -> fragment (K step, B columns then A rows).
        last_use: fragment -> WMMA. last_stores: WMMA -> step as in _store_plan.
        last_rows: last WMMA of a group of block rows -> its rows."""
        self.last_rows, per_row = {}, self.nr * RING_STEPS
        for first in range(0, self.mr, rows):
            group = range(first, min(first + rows, self.mr))
            self.last_rows[min(group.stop * per_row, self.nw * RING_STEPS) - 1] = group
        self.order = [
            (a, b, sub)
            for first in range(0, self.mr, rows)
            for sub in range(RING_STEPS)
            for a in range(first, min(first + rows, self.mr))
            for b in range(self.columns(a))
        ]
        first_use, self.last_use, done = {}, {}, {}
        for t, (a, b, sub) in enumerate(self.order):
            for f in ((sub, b), (sub, self.a_fragment(a, b))):
                first_use.setdefault(f, t)
                self.last_use[f] = t
            if sub == RING_STEPS - 1:
                done[a, b] = t + 4
        for b in range(self.columns(7), self.nr):
            done[7, b] = done.get(
                (7, self.columns(7) - 1)
            )  # the free places of the edge row
        self.loads, t = {}, 0
        for f in sorted(
            (f for f in first_use if f[0] >= self.depth), key=first_use.get
        ):
            t = max(t, first_use[f] - lead)
            self.loads[t] = f
            t += 1
        blocks = range(self.mr if stores else 0)
        to_scratch = [(a, i) for a in blocks for i in range(self.pieces)]
        to_load = [(a, i) for a in blocks for i in range(self.nst)]
        to_store, loaded = list(to_load), {}
        s_left, l_left = [self.pieces] * self.mr, [self.nst] * self.mr
        # Shared scratch: a barrier makes finished block rows visible to the other wave.
        # last_sync: WMMA -> (signal?, last WMMA whose LDS work is waited for)
        self.last_sync, wait_at, wait_for = {}, None, None
        s_done, l_done, full, empty = {}, {}, set(), set()
        self.last_stores, t, t_b, n = {}, 0, -pace, len(self.order)
        while to_store:
            if t == wait_at:
                self.last_sync[t] = (False, 0)
                full |= {a for a, at in s_done.items() if at <= wait_for}
                empty |= {a for a, at in l_done.items() if at <= wait_for}
                wait_at = None
            elif wait_at is None and self.shared:
                settled = t - (self.settle if t < n else 1)
                if any(
                    at <= settled for a, at in s_done.items() if a not in full
                ) or any(
                    at <= settled
                    for a, at in l_done.items()
                    if a not in empty and to_scratch
                ):
                    self.last_sync[t] = (True, settled)
                    wait_for, wait_at = settled, t + (6 if t < n else 1)
            if t not in self.loads:
                a, i = to_scratch[0] if to_scratch else (0, 0)
                if (
                    to_store[0] in loaded
                    and t >= loaded[to_store[0]] + latency
                    and (t >= n or t >= t_b + pace)
                ):
                    self.last_stores[t], t_b = ("B", *to_store.pop(0)), t
                elif (
                    to_load
                    and to_load[0][0] in full
                    and len(to_store) - len(to_load) < (16 if t < n else 48)
                ):
                    seg = to_load.pop(0)
                    self.last_stores[t], loaded[seg] = ("L", *seg), t
                    l_left[seg[0]] -= 1
                    if not l_left[seg[0]]:
                        l_done[seg[0]] = t
                        if not self.shared:
                            empty.add(seg[0])
                elif (
                    to_scratch
                    and t >= done[a, i * 2 // self.ob]
                    and (a < self.q or a - self.q in empty)
                ):
                    self.last_stores[t] = ("S", *to_scratch.pop(0))
                    s_left[a] -= 1
                    if not s_left[a]:
                        s_done[a] = t
                        if not self.shared:
                            full.add(a)
            t += 1


def _vec(count, ty):
    return ir.VectorType.get([count], ty)


def _fence(v):
    """A copy of an address with a register of its own: loads then differ only in the instruction offset."""
    f = llvm.bitcast(T.f32, fx.as_ir_value(v))
    f = llvm.call_intrinsic(T.f32, "llvm.arithmetic.fence", [f], [], [])
    return fx.Int32(llvm.bitcast(T.i32, f))


def _pin(v):
    """Keep the register of v up to here: a load into an operand of a running WMMA waits for the whole pipe."""
    llvm.call_intrinsic(None, "llvm.fake.use", [fx.as_ir_value(v)], [], [])


def _udiv(a, b):
    q = fx.Int32(arith.divui(fx.as_ir_value(a), fx.as_ir_value(fx.Int32(b))))
    if isinstance(b, int):
        return q
    # LLVM divides by a variable in VGPRs. Back to an SGPR: otherwise every store that uses the result becomes a loop
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(q)))


def _for(count, init, body):
    idx = ir.IndexType.get()
    if isinstance(count, int):
        stop = arith.constant(idx, count)
    else:
        stop = arith.index_cast(idx, fx.as_ir_value(count))
    zero, one = arith.constant(idx, 0), arith.constant(idx, 1)
    op = scf.ForOp(zero, stop, one, [fx.as_ir_value(v) for v in init])
    op.attributes["loop_annotation"] = ir.Attribute.parse(
        "#llvm.loop_annotation<unroll = <count = 1 : i32, disable = true>>"
    )
    with ir.InsertionPoint(op.body):
        i = fx.Int32(arith.index_cast(T.i32, op.induction_variable))
        out = body(i, list(op.inner_iter_args))
        scf.YieldOp([fx.as_ir_value(v) for v in out])
    return list(op.results)


def _local(v):
    """A copy of a uniform value: a branch on it needs one compare and no lane mask.

    The empty asm keeps the copy in an SGPR; readfirstlane in its place costs 0.4 to 1.8% at M = 8192.
    """
    return fx.Int32(
        llvm.inline_asm(T.i32, [fx.as_ir_value(v)], "", "=s,0", has_side_effects=True)
    )


def _likely(cond):
    """Branch hint: the `then` side stays in line."""
    BOOL = ir.IntegerType.get_signless(1)
    true = arith.constant(BOOL, 1)
    return llvm.call_intrinsic(
        BOOL, "llvm.expect.i1", [fx.as_ir_value(cond), true], [], []
    )


def _if(cond, then, other=None, types=()):
    op = scf.IfOp(fx.as_ir_value(cond), list(types), has_else=other is not None)
    for region, fn in zip(op.regions, (then, other)):
        if fn is None:
            continue
        if len(region.blocks) == 0:
            region.blocks.append()
        with ir.InsertionPoint(region.blocks[0]):
            out = fn()
            scf.YieldOp([fx.as_ir_value(v) for v in out] if types else [])
    return list(op.results)


def _rows(values, count):
    return [list(values[i : i + count]) for i in range(0, len(values), count)]


def _flat(rows):
    return [v for row in rows for v in row]


def ring_workgroups(m, n, tile_m, tile_n, cluster_m, cluster_n):
    """Workgroups of a launch: whole clusters, at most one workgroup per CU."""
    tiles = -(-m // (tile_m * cluster_m)) * -(-n // (tile_n * cluster_n))
    peers = cluster_m * cluster_n
    return min(tiles, RING_CUS // peers) * peers


def _gated_activation(gate, up, gate_beta, up_beta):
    """b tanh(g / b) sigmoid(g) * c tanh(u / c) of eight BF16 gate and up values, at most 1 ulp from exact rounding.

    A generator of GATED_STEPS steps of about four operations, for a schedule that puts them between WMMAs. The last
    step yields the BF16 result. b c sigmoid(g) is 1 / (2^(-g log2(e) - log2(b c)) + 1 / (b c)).
    Raw operations: FlyDSL has none on pairs of FP32 values."""
    f32, v2f, v2b, v4b = T.f32, _vec(2, T.f32), _vec(2, T.bf16), _vec(4, T.bf16)

    def const(v):
        return vector.from_elements(v2f, [arith.constant(f32, v)] * 2)

    def each(name, v):
        parts = (vector.extract(v, [], [i]) for i in range(2))
        name = f"llvm.amdgcn.{name}.f32"  # FlyDSL has no wrapper for these
        parts = [llvm.call_intrinsic(f32, name, [part], [], []) for part in parts]
        return vector.from_elements(v2f, parts)

    def pair(v, i):
        return arith.extf(v2f, llvm.shufflevector(v2b, v, v, [2 * i, 2 * i + 1]))

    scale, pairs = gate_beta * up_beta, range(4)
    u, d, tg, tu, out = ([None] * 4 for _ in range(5))
    for i in pairs:
        v = pair(gate, i)
        d[i] = mmath.fma(v, const(-math.log2(math.e)), const(-math.log2(scale)))
        tg[i] = arith.mulf(v, const(1 / gate_beta))
        yield
    for i in pairs:
        d[i] = each("exp2", d[i])
        u[i] = pair(up, i)
        yield
    for i in pairs:
        d[i] = arith.addf(d[i], const(1 / scale))
        tg[i] = each("tanh", tg[i])
        tu[i] = arith.mulf(u[i], const(1 / up_beta))
        yield
    for i in pairs:
        d[i] = each("rcp", d[i])
        tu[i] = each("tanh", tu[i])
        yield
    for i in pairs:
        out[i] = arith.mulf(arith.mulf(tg[i], tu[i]), d[i])
        out[i] = arith.truncf(v2b, out[i])
        if i < 3:
            yield
    halves = [llvm.shufflevector(v4b, *out[i : i + 2], [0, 1, 2, 3]) for i in (0, 2)]
    yield llvm.shufflevector(_vec(8, T.bf16), *halves, list(range(8)))


def _tdm_ring_body(x, w, y, m, lds, p, outputs=None, grouped_lds=False):
    if "wave" in p.opts:
        # No fx op sets the wave scheduling mode.
        llvm.inline_asm(
            None,
            [],
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1",
            "~{memory}",
            has_side_effects=True,
        )
    raw, i32, i64 = fx.as_ir_value, fx.Int32, fx.Int64
    v8b, v16b, v8f = _vec(8, T.bf16), _vec(16, T.bf16), _vec(8, T.f32)
    v4i, v8i = _vec(4, T.i32), _vec(8, T.i32)
    ptr3 = llvm.PointerType.get(address_space=3)
    wave, lane = i32(rocdl.wave_id()), fx.thread_idx.x & 31
    wm, wn = wave >> 1, wave & 1
    row_bytes, clusters = p.row_bytes, RING_CUS // p.cs
    half_m, half_n = p.tm // 2, p.tn // 2

    def ds_load(addr):
        return llvm.load(v8b, llvm.inttoptr(ptr3, raw(addr)), alignment=16)

    def ds_store(v, addr):
        llvm.store(raw(v), llvm.inttoptr(ptr3, raw(addr)), alignment=16)

    def order():
        rocdl.sched_barrier(0)

    def signal_cluster():
        """cluster_signal_once_per_wg with the signal in line: the far branch costs 55 clocks per call."""
        leader = _likely(_local(wave) == 0)
        _if(leader, lambda: rocdl.s_barrier_signal(CLUSTER_BARRIER))

    # ---- tile order. The L2 has two halves that share nothing: XCDs 1 to 4 and the others. Each half of the
    # clusters works through one half of the tile list, and the list goes column by column through strips of rows
    if p.cs > 1:
        cluster_signal_once_per_wg()  # peers meet once, so that their first requests merge
        cq, cc = i32(rocdl.cluster_id_x(T.i32)), i32(rocdl.cluster_workgroup_id_x())
    else:
        cq, cc = i32(fx.block_idx.x), i32(0)
    cx = cc % p.cm if p.cm > 1 else i32(0)
    cy = cc // p.cm if p.cn > 1 else i32(0)
    cluster_rows = EDGE4_ROWS if p.edge4 else p.tm * p.cm
    rows_m = _udiv(m + cluster_rows - 1, cluster_rows)
    cols_n = -(-p.n // (p.tn * p.cn))
    total = rows_m * cols_n
    many = total >= clusters
    # cluster ids go round the XCDs: neighbours in the list are on one XCD
    xcd, step, split = cq & 7, clusters // 2, (total + 1) >> 1
    far = (xcd >= 1) & (xcd <= 4)
    end = far.select(total, split)
    u0 = far.select(
        split + xcd * (clusters // 8) - clusters // 8, (xcd & 3) * (clusters // 8)
    )
    u0 = many.select(u0 + (cq >> 3), cq)
    rounds = many.select(_udiv(end - u0 + step - 1, step), i32(1))
    strip = max(1, p.strip // p.cm)
    full = _udiv(rows_m, strip) * strip
    low = fx.max(rows_m - full, i32(1))  # rows of the last strip, if it is not full
    inv_low = _udiv(
        low + 65535, low
    )  # v // low = v * inv_low >> 16: a division for every tile costs 1% on small K
    is_b, half = (
        wave >= 2,
        wave & 1,
    )  # waves 0, 1 fetch the halves of the X tile, waves 2, 3 those of W
    rows = is_b.select(i32(half_n), i32(half_m))
    # As a constant this bound turns the clamp of `valid` into v_med3_i32 and the descriptor into VGPR copies
    rows = i32(rocdl.readfirstlane(T.i32, raw(rows)))
    if grouped_lds and outputs is None:
        rows = _local(rows)
    src = is_b.select(i64(fx.ptrtoint(w)), i64(fx.ptrtoint(x)))
    limit = is_b.select(i32(p.n), m)

    if p.edge:
        # Windows of 256 rows every 240: 8 of them cover 1936 rows, 4 strips cover M <= 7744. The 16 shared rows
        # are split between the neighbours, every element has one writer.
        track = (u0 & 1) * 4 + cx
        phase = track * 2 + wave * 4
        if p.edge4:  # the cluster alone covers 976 rows

            def pick(values, i):
                out = i32(values[0])
                for j, v in enumerate(values[1:], 1):
                    out = (i == j).select(i32(v), out)
                return out

            own = pick(EDGE4_COLUMNS, cx * 4 + wm * 2 + wn)
            edge_base, edge_count = (pick(v, cx * 2 + wm) for v in zip(*EDGE4_BLOCKS))

    def tile(u):
        """Tensor load address and valid rows of this wave, output offset and columns left of tile u."""
        s = _udiv(u, strip * cols_n)
        v = u - s * (strip * cols_n)
        whole = s * strip < full
        col = whole.select(_udiv(v, strip), (v * inv_low) >> 16)
        row = s * strip + v - col * whole.select(i32(strip), low)
        mt = (row * p.cm + cx) * p.tm
        if p.edge:
            mt = (row >> 1) * 1936 + track * 240
        if p.edge4:
            mt = row * EDGE4_ROWS + cx * 240
        nt = (col * p.cn + cy) * p.tn
        start = is_b.select(nt, mt) + half * rows
        valid = fx.max(
            i32(0), fx.min(rows, limit - start)
        )  # TDM fills the other rows with 0
        base = src + i64((start < limit).select(start, i32(0))) * (p.ks * RING_K * 2)
        nt = nt if p.shared else nt + wn * half_n
        mt = mt if p.edge else mt + wm * half_m
        return [base, valid, mt * row_bytes + nt * p.yb, p.n - nt]

    # ---- tensor loads. By hand: tdm_ops would build the whole descriptor for every load, only its address changes
    mask_x = sum(1 << (i * p.cm) for i in range(p.cn)) if p.cn > 1 else 0
    mask_w = (1 << p.cm) - 1 if p.cm > 1 else 0
    word0 = is_b.select(i32(mask_w) << (cy * p.cm), i32(mask_x) << cx)
    word0 = word0 | ((1 << 20) | (5 << 22) | (3 << 25))  # 16 B pad after every 256 B
    dst = lds + is_b.select(p.tm + half * half_n, half * half_m) * RING_PITCH
    dst0 = [dst + s * p.slot for s in range(p.slots)]
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()

    def group1(valid):
        width = i32(RING_K * 2 << 16)
        words = [word0, width, valid << 16, width, rows]
        words += [i32(p.ks * RING_K * 2), i32(1 << 16), i32(0)]
        return vector.from_elements(v8i, [raw(v) for v in words])

    def group0(dst, base, stage):
        addr = raw(base + stage * RING_K * 2)
        lo = i32(arith.trunci(T.i32, addr))
        hi = i32(arith.trunci(T.i32, arith.shrui(addr, raw(i64(32)))))
        words = (i32(1), dst, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        return vector.from_elements(v4i, [raw(v) for v in words])

    def tensor_load(g0, g1):
        # gfx1250 context-save workaround. The next issued instruction must be V_NOP.
        rocdl.sched_barrier(0)
        rocdl.tensor_load_to_lds(g0, g1, z4, z4, z8, cache_policy=0)
        rocdl.sched_barrier(0)
        llvm.inline_asm(None, [], "v_nop", "", has_side_effects=True)
        rocdl.sched_barrier(0)

    # ---- the first requests go out before anything else
    first_tile = tile(u0)
    g1 = group1(first_tile[1])
    if p.cs > 1:
        cluster_wait()
    for s in range(p.slots):
        tensor_load(group0(dst0[s], first_tile[0], s), g1)
    order()
    # the hardware loads the first 32 KB of the code before the waves start; after other kernels the rest comes line by line
    code = prefetch_kernel_code(4, code_span=True)
    if p.gated and not p.single:
        prefetch_code_end(code, 4, 4)  # the way from a tile to the next one
    order()

    # ---- LDS addresses of this lane: fragments of X and W, output scratch
    lane_k = (lane & 15) * RING_PITCH + (lane >> 4) * 16
    slot0 = [lds + s * p.slot for s in range(p.slots)]
    if p.edge:
        # 7 x 7 blocks inside and 4 of the edge rows. The other wave of the pair has the other 7 columns.
        cols = [(phase + b + (4 - wn if b >= 4 else 0)) % 14 for b in range(7)]
        ends = (phase + b < 14 for b in (0, 2))
        if p.edge4:
            cols = [(own >> (24 - 4 * b)) & 15 for b in range(7)]
            ends = (edge_base + (cols[b] + 28 - edge_base) % 14 < 14 for b in (0, 2))
        w_at = [v * (16 * RING_PITCH) for v in cols]
        inner = 1 + wm * 7
        rows_x = [inner + a for a in range(7)]
        rows_x += [first.select(i32(0), i32(15)) for first in ends]
        x_at = [v * (16 * RING_PITCH) for v in rows_x]
        px0 = [_fence(s + lane_k) for s in slot0]
        pw0 = [_fence(s + p.tm * RING_PITCH + lane_k) for s in slot0]
    else:
        w_at = [b * 16 * RING_PITCH for b in range(p.nr)]
        x_at = [a * 16 * RING_PITCH for a in range(p.mr)]
        px0 = [_fence(s + wm * half_m * RING_PITCH + lane_k) for s in slot0]
        pw0 = [_fence(s + (p.tm + wn * half_n) * RING_PITCH + lane_k) for s in slot0]
    # with a shared scratch the two waves of a row fill the halves of its rows and store 8 whole rows each
    group = wm if p.shared else wave
    scratch = lds + p.slots * p.slot + group * (p.q * 16 * p.pitch)
    put = scratch + (lane & 15) * p.pitch + (lane >> 4) * (16 * p.ob // 2)
    put = _fence(put + wn * (p.nr * 16 * p.ob) if p.shared and not p.edge else put)
    row, seg = lane // p.seg, lane % p.seg
    inside = row < p.rps
    seg_bytes = 16 * p.ob // p.yb  # of an output segment in the scratch
    row = inside.select(row, i32(0)) + (wn * 8 if p.shared else 0)
    at_seg = (seg >> 1) * 64 + (seg & 1) * 16 if p.gated else seg * seg_bytes
    get = _fence(scratch + row * p.pitch + at_seg)
    out0 = _fence(inside.select(row * row_bytes + seg * 16, i32(RING_DROP)))
    if p.edge:  # which segments of the shared rows are ours, and at which end
        if not p.edge4:
            edge_base, edge_count = 2 * track + wm * 8, 8
        block = (
            (seg >> 1) * 2 if p.gated else seg >> 1
        )  # a pair of columns has one owner
        edge_col = (block + 28 - edge_base) % 14
        edge_at = edge_base + edge_col
        keep_edge = (edge_col < edge_count) & (edge_at < 28)
        edge_row = (edge_at < 14).select(i32(0), i32(15))
    size = i64(m) * row_bytes
    rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(y, num_records_bytes=size))
    edge = p.n % (p.tn * p.cn) != 0

    def store_offsets(left, old):
        """Store offset of this lane for one tile; segments at or past column N are dropped.

        Every tile gets a copy of its own: LLVM would otherwise share or hoist `offset + constant`, one
        register for every store."""
        if not edge:
            return _fence(old)
        return _fence((seg * 16 < left * p.yb).select(out0, i32(RING_DROP)))

    def output_bases(out):
        """Offsets of the block rows inside and of the edge row, from the result of store_offsets."""
        if not p.edge:
            return out, out
        inside = _fence(out + inner * (16 * row_bytes))
        out = keep_edge.select(out, i32(RING_DROP))
        return inside, _fence(out + edge_row * (16 * row_bytes))

    def y_address(block, i, bases):
        """Buffer address of store i of a block row; `bases` is the result of output_bases."""
        # nuw: LLVM otherwise keeps the add instead of an instruction offset
        nuw = arith.IntegerOverflowFlags.nuw
        at_edge = p.edge and block == 7
        row = (0 if at_edge else block * 16) + i * p.rps
        to = raw(i32(row * row_bytes))
        return arith.addi(raw(bases[at_edge]), to, overflow_flags=nuw)

    no_flags = ir.IntegerAttr.get(T.i32, 0)
    store_flags = (
        ir.IntegerAttr.get(T.i32, 1) if "nt" in p.opts else no_flags
    )  # TH_STORE_NT

    def add_y(sums, y_old):
        """BF16 segment of Y + the FP32 sums, rounded once."""
        lo, hi = (llvm.bitcast(_vec(4, T.f32), v) for v in sums)
        sums = llvm.shufflevector(v8f, lo, hi, list(range(8)))
        y_old = arith.extf(v8f, llvm.bitcast(v8b, y_old))
        return arith.truncf(v8b, arith.addf(sums, y_old))

    def store_outputs(res, offset, left, rows, first_block=0):
        """Block rows `rows` of `res`, block row first_block + row of a finished tile, to the outputs of a multi-output kernel.

        outputs: (kind, columns of W, betas, pointer). "gated" columns are pairs of 16 gate and 16 up columns for 16
        activated BF16 columns, "f32" and "bf16" columns are stored as they are. Every lane has 16-byte pieces of 16
        rows: the scratch turns them into whole lines. Lines that are written in parts cost 2 to 8 us per launch.
        """
        col = p.n - left
        top = (offset - col * p.yb) // row_bytes + i32(first_block) * 16
        scratch = lds + p.slots * p.slot + wave * (16 * LINE_PITCH)
        put = scratch + (lane & 15) * LINE_PITCH

        def store(output, first, blocks):
            kind, columns, betas, ptr = output
            step, elem = 2 if kind == "gated" else 1, 4 if kind == "f32" else 2
            pieces = elem // 2  # of a lane in a block
            line = columns // step * elem  # bytes of a row
            size = i64(m) * line
            dst = rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(ptr, num_records_bytes=size)
            )
            parts, starts = [], blocks[::step]
            while starts:  # parts of 1, 2 or 4 pieces: they divide the 32 lanes
                count = 1 << min(4 // pieces, len(starts)).bit_length() - 1
                parts.append(starts[:count])
                starts = starts[count:]
            for a, part in itertools.product(rows, parts):
                for i, b in enumerate(part):
                    to = put + i * 32 * pieces + (lane >> 4) * 16 * pieces
                    values = res[a][b : b + step]
                    if kind == "f32":
                        v = llvm.bitcast(v8i, *values)
                        ds_store(llvm.shufflevector(v4i, v, v, [0, 1, 2, 3]), to)
                        ds_store(llvm.shufflevector(v4i, v, v, [4, 5, 6, 7]), to + 16)
                        continue
                    if p.ob != 2:
                        values = [arith.truncf(v8b, v) for v in values]
                    if kind == "gated":
                        *_, v = _gated_activation(*values, *betas)
                        values = [v]
                    ds_store(*values, to)
                count = len(part) * pieces  # buffer stores, each of 16 / count rows
                seg, line_row = lane % (2 * count), lane // (2 * count)
                at = ((col - first) // step + part[0] // step * 16) * elem + seg * 16
                for i in range(count):
                    row = i * (16 // count) + line_row
                    v = llvm.bitcast(
                        v4i, ds_load(scratch + row * LINE_PITCH + seg * 16)
                    )
                    to = raw((top + a * 16 + row) * line + at)
                    raw_rocdl.raw_ptr_buffer_store(
                        v, dst, to, raw(i32(0)), aux=no_flags
                    )
                order()

        def choose(i, first, blocks):
            """The output that the column blocks belong to; blocks past the last column of W are dropped."""
            end = first + outputs[i][1]
            other = (
                (lambda: choose(i + 1, end, blocks)) if i + 1 < len(outputs) else None
            )
            _if(
                col + blocks[0] * 16 < end,
                lambda: store(outputs[i], first, blocks),
                other,
            )

        # One branch for all columns of a wave if no output ends inside them, else one for every 32 columns
        ends = itertools.accumulate(columns for _, columns, _, _ in outputs)
        group = p.nr if all(end % half_n == 0 for end in ends) else 2
        for b in range(0, p.nr, group):
            choose(0, 0, range(b, b + group))

    def store_step(kind, block, i, blocks, segs, offset, out, y_old):
        """One step of a store plan. `offset` is the tile offset, `y_old` the segments of the old Y."""
        at = block % p.q * 16 * p.pitch
        if kind == "S":
            if p.ob == 2:
                # the free places of the edge row take any value, their stores are dropped
                v = blocks[block][i if i < p.columns(block) else 0]
                to = (cols[i] if p.edge else i) * 32
            else:
                j, h = divmod(i, 2)
                v, half_row = blocks[block][j], range(4 * h, 4 * h + 4)
                v = llvm.shufflevector(_vec(4, T.f32), v, v, list(half_row))
                to = j * 64 + h * 16
            ds_store(v, put + (at + to))
        elif kind == "L":
            to = i * p.rps * p.pitch
            segs[block, i] = ds_load(get + (at + to))
            if p.residual or p.gated:
                other = 32 if p.gated else 16
                segs[block, i] = (segs[block, i], ds_load(get + (at + to + other)))
        elif kind == "A":
            i = i[0]
            if isinstance(segs[block, i], tuple):
                segs[block, i] = _gated_activation(*segs[block, i], *p.gated)
            for _ in range(GATED_PACE):
                last = next(segs[block, i])
            if last is not None:
                segs[block, i] = last
        elif kind == "B":
            if p.residual:
                segs[block, i] = add_y(segs[block, i], y_old[block * p.nst + i])
            if p.gated and isinstance(segs[block, i], tuple):
                *_, segs[block, i] = _gated_activation(*segs[block, i], *p.gated)
            v, to = llvm.bitcast(v4i, raw(segs[block, i])), y_address(block, i, out)
            raw_rocdl.raw_ptr_buffer_store(v, rsrc, to, raw(offset), aux=store_flags)
        else:
            _pin(segs.pop((block, i)))

    def fragment_half(px, pw, slot, q, k_offset):
        """Load q of a K step: two 16-byte halves for every W fragment, then for every X fragment."""
        f = q >> 1
        base = pw[slot] + w_at[f] if f < p.nr else px[slot] + x_at[f - p.nr]
        return ds_load(base + (k_offset + (q & 1) * 32))

    def join(halves):
        return llvm.shufflevector(v16b, *halves, list(range(16)))

    def wmma(b, a, acc, final):
        out = raw_rocdl.wmma_f32_16x16x32_bf16_(v8f, b, a, acc)
        # BF16 output: round to nearest even here, the BF16 form of the WMMA truncates
        if final and p.ob == 2:
            return arith.truncf(v8b, out)
        return out

    zero = raw(fx.full(8, 0.0, fx.Float32))
    last, last_use = {}, {}  # position in a K step -> fragments that end there
    for i in range(p.nw):
        a, b = divmod(i, p.nr)
        last[b] = last[p.a_fragment(a, b)] = i
    for f, i in last.items():
        last_use.setdefault(i, []).append(f)
    fragments = list(range(p.nf))  # in the order of their loads
    if p.single and p.residual:  # the two that the first WMMA needs come first
        fragments = [0, p.nr] + [f for f in fragments if f not in (0, p.nr)]

    def stages(first, count, st, refill, wait_next, stores=None, begin=0):
        """Stages first + begin .. first + count - 1 of a tile (first None: a turn of the middle loop, or of the
        loop over the block rows of the last tile if there are stores)."""
        plan = p.row_turns if p.gated and p.row_turns else p.stores
        start = (
            0
            if first is None and stores
            else None if first is None else first * RING_STEPS * p.nw
        )
        acc, h, segs = st["acc"], st["h"], st["segs"]
        issue, held, loads, slot_loads, issued = None, {}, 0, 0, []
        last_store = max(plan) if stores and p.shared else -1
        end = count * RING_STEPS * p.nw - 1
        for s, sub in itertools.product(range(begin, count), range(RING_STEPS)):
            slot, stage = s % p.slots, None if first is None else first + s
            h.append([[None, None] for _ in range(p.nf)])
            nxt = h[p.depth]
            ahead = sub + p.depth
            nxt_slot = (slot + ahead // RING_STEPS) % p.slots
            final = stage == p.ks - 1 and sub == RING_STEPS - 1
            frag = [join(v) for v in h[0]]
            first_load, q = p.first_load(sub), 0
            for i in range(p.nw):
                pos, t = sub * p.nw + i, (s * RING_STEPS + sub) * p.nw + i
                # LDS work that a barrier signal at this point makes visible to the other waves
                storing = start is not None and start + t <= last_store
                settled = (
                    issued[-p.settle] if storing and len(issued) >= p.settle else 0
                )
                a, b = divmod(i, p.nr)
                old = zero if stage == 0 and sub == 0 else acc[a][b]
                new = wmma(frag[b], frag[p.a_fragment(a, b)], old, final)
                (st["res"] if final else acc)[a][b] = new
                if final and first_load - 4 <= i < min(first_load + p.nld, p.nw - 1):
                    release = min(t + 4, t - i + p.nw - 1)
                    held.setdefault(release, []).append(old)
                if pos == p.sig1:
                    order()
                    # all loads from this slot are done
                    rocdl.s_wait_dscnt(loads - max(slot_loads, settled))
                    rocdl.s_barrier_signal(WG_BARRIER)
                if pos == p.sig1 + 2:
                    order()
                    issue = refill(s, slot)
                if pos == p.w1:
                    order()
                    rocdl.s_barrier_wait(WG_BARRIER)
                    issue()
                if pos == p.sig2:
                    order()
                    wait_next(s)
                    if storing:
                        rocdl.s_wait_dscnt(loads - settled)
                    rocdl.s_barrier_signal(WG_BARRIER)
                if pos == p.w2:
                    order()
                    rocdl.s_barrier_wait(WG_BARRIER)
                # Keep the cluster peers in step
                syncs = p.cs > 1 and slot % p.sync == 0
                if syncs and pos == p.syn1:
                    order()
                    signal_cluster()
                    order()
                if syncs and pos == p.syn2:
                    order()
                    cluster_wait()
                    order()
                if first_load <= i:
                    if grouped_lds:
                        # Issue consecutive LDS reads in one batch. Each batch
                        # stays in this K substep and ends before the next
                        # signal, wait, refill or tensor load. Thus every
                        # explicit wait sees the same number of pending reads.
                        bounds = (p.w1, p.w2, p.sig1, p.sig1 + 2, p.sig2)
                        if syncs:
                            bounds += (p.syn1, p.syn2)
                        limit = min([v - sub * p.nw for v in bounds if v > pos] + [p.nw])
                        q_end = 2 * p.nf
                        if limit < p.nw:
                            q_end = min(q_end, 2 * (limit - first_load))
                    else:
                        q_end = 2 * p.nf if i == p.nw - 1 else min(q + 2, 2 * p.nf)
                    for qi in range(q, q_end):
                        k_offset = ahead % RING_STEPS * 64
                        f, h_ = fragments[qi >> 1], qi & 1
                        nxt[f][h_] = fragment_half(
                            st["px"], st["pw"], nxt_slot, 2 * f + h_, k_offset
                        )
                        loads += 1
                        if ahead == RING_STEPS - 1:
                            slot_loads = loads
                    q = q_end
                tile_t = None if start is None else start + t
                if tile_t in p.y_loads:
                    block, n = p.y_loads[tile_t]
                    to, offset = y_address(block, n, st["to_y"][1]), st["to_y"][0]
                    old_y = raw_rocdl.raw_ptr_buffer_load(
                        v4i, rsrc, to, raw(offset), aux=no_flags
                    )
                    st["y_old"][block * p.nst + n] = old_y
                if stores:
                    for kind, block, n in plan.get(tile_t, ()):
                        store_step(kind, block, n, st["out"], segs, *stores)
                        two = kind == "L" and (p.residual or p.gated)
                        loads += 2 if two else kind in "SL"
                issued.append(loads)
                ending = [frag[f] for f in last_use.get(i, ())]
                held.setdefault(min(t + 4, end), []).extend(ending)
                for v in held.pop(t, ()):
                    _pin(v)
                order()
            h.pop(0)

    def store_sums(steps, segs, st):
        """Add the old Y to the segments of `steps`, then store them."""
        offset, out = st["to_y"]
        for block, i in steps:
            old_y = st["y_old"][block * p.nst + i]
            segs[block, i] = add_y(segs[block, i], old_y)
        for block, i in steps:
            v, to = llvm.bitcast(v4i, raw(segs[block, i])), y_address(block, i, out)
            raw_rocdl.raw_ptr_buffer_store(v, rsrc, to, raw(offset), aux=store_flags)
        return [segs[step] for step in steps]

    def last_stage(slot, st):
        """The last stage of the last tile: no refills, no barriers, stores as soon as rows are done."""
        acc, res, segs = st["acc"], st["res"], {}
        frag = {(d, f): join(v) for d, h in enumerate(st["h"]) for f, v in enumerate(h)}
        n, held, late, loads, issued = len(p.order), {}, [], 0, []
        # Issue finished output stores in parallel with later scratch work.
        # Preserve the original LDS schedule, barriers and VGPR lifetimes.
        early = {}
        if p.early_stores:
            loaded, previous = {}, -1
            for at, (kind, block, i) in sorted(p.last_stores.items()):
                if kind == "L":
                    loaded[block, i] = at
                elif kind == "B":
                    previous = min(at, max(loaded[block, i] + 10, previous + 1))
                    early[previous] = (block, i, at)
        waiting = []  # segments of Y: 8 at a time are added, then stored
        for t in range(max(n, max(p.last_stores, default=0) + 1)):
            if t < n:
                a, b, sub = p.order[t]
                old, final = acc[a][b], sub == RING_STEPS - 1
                used = ((sub, b), (sub, p.a_fragment(a, b)))
                new = wmma(frag[used[0]], frag[used[1]], old, final)
                (res if final else acc)[a][b] = new
                ending = [frag[f] for f in used if p.last_use[f] == t]
                ending = [old] * final + ending
                held.setdefault(min(t + 4, n - 1), []).extend(ending)
            if t in p.last_sync:
                signal, settled = p.last_sync[t]
                order()
                if signal:
                    rocdl.s_wait_dscnt(loads - (issued[settled] if settled >= 0 else 0))
                    rocdl.s_barrier_signal(WG_BARRIER)
                else:
                    rocdl.s_barrier_wait(WG_BARRIER)
                order()
            if t in p.loads:
                loads += 2
                sub, f = p.loads[t]
                halves = (2 * f, 2 * f + 1)
                frag[sub, f] = join(
                    [
                        fragment_half(st["px"], st["pw"], slot, q, sub * 64)
                        for q in halves
                    ]
                )
            for block, i in p.late_y.get(t, ()):
                offset, out = st["to_y"]
                st["y_old"][block * p.nst + i] = raw_rocdl.raw_ptr_buffer_load(
                    v4i, rsrc, y_address(block, i, out), raw(offset), aux=no_flags
                )
            if outputs is None and t in p.last_stores:
                kind, block, i = p.last_stores[t]
                two = kind == "L" and (p.residual or p.gated)
                loads += 2 if two else kind in "SL"
                if kind == "B" and p.early_stores:
                    pass  # issued separately below
                elif kind == "B" and p.single and p.residual:
                    waiting.append((block, i))
                    if len(waiting) == 8:
                        late += store_sums(waiting, segs, st)
                        waiting = []
                else:
                    store_step(kind, block, i, res, segs, *st["to_y"], st["y_old"])
                    if kind == "B":
                        group = held.setdefault(t + 10, []) if t + 10 < n else late
                        group.append(segs[block, i])
            if t in early:
                block, i, at = early[t]
                store_step("B", block, i, res, segs, *st["to_y"], st["y_old"])
                group = held.setdefault(at + 10, []) if at + 10 < n else late
                group.append(segs[block, i])
            issued.append(loads)
            for v in held.pop(t, ()):
                _pin(v)
            order()
            if outputs and t in p.last_rows:
                store_outputs(res, *st["place"], p.last_rows[t])
        for v in late + store_sums(waiting, segs, st):
            _pin(v)

    # ---- wait for the first slot
    rocdl.s_wait_tensorcnt(p.slots - 1)
    fx.gpu.barrier()
    h0 = [
        fragment_half(px0, pw0, 0, q, d * 64)
        for d in range(p.depth)
        for q in range(2 * p.nf)
    ]
    blocks, regs_h = p.nw, 2 * p.nf * p.depth
    result = v8b if p.ob == 2 else v8f
    olds = p.mr * p.nst if p.residual else 0

    def history(values):
        return _rows(_rows(values, 2), p.nf)

    def tile_loop(r, args):
        it = iter(args)

        def take(count, ty=lambda v: v):
            return [ty(next(it)) for _ in range(count)]

        (base,), (valid, offset, left) = take(1, i64), take(3, i32)
        old_offset, old_out = take(2, i32)
        px, pw, to = (take(p.slots, i32) for _ in range(3))
        y_before = take(olds)
        h, res = history(take(regs_h)), _rows(take(blocks), p.nr)
        more = r + 1 < rounds
        go = lambda: _likely(_local(rounds - 1 - r) != 0)
        nxt = tile(u0 + (r + 1) * step)
        g1, g1_next = group1(valid), group1(nxt[1])
        empty = [[None] * p.columns(a) for a in range(p.mr)]
        st = {"acc": [list(v) for v in empty], "res": [list(v) for v in empty]}
        out = store_offsets(left, old_out)
        st |= {"h": h, "out": res, "px": px, "pw": pw, "segs": {}}
        st |= {"to_y": (offset, output_bases(out)), "y_old": [None] * olds}
        st["place"] = (offset, left)

        def hooks(first):
            """Refill and wait of the stages from `first` on; past its end the ring takes the next tile."""

            def refill(s, slot):
                stage = first + s + p.slots
                if stage < p.ks:
                    g0 = group0(to[slot], base, stage)
                    return lambda: tensor_load(g0, g1)
                g0 = group0(to[slot], nxt[0], stage - p.ks)
                return lambda: _if(go(), lambda: tensor_load(g0, g1_next))

            def wait_next(s):
                to_come = p.ks - 2 - (first + s)  # loads that still come in a last tile
                if to_come >= p.open:
                    rocdl.s_wait_tensorcnt(p.open)
                else:
                    _if(
                        go(),
                        lambda: rocdl.s_wait_tensorcnt(p.open),
                        lambda: rocdl.s_wait_tensorcnt(max(0, to_come)),
                    )

            return refill, wait_next

        old = None
        if not outputs and not p.single:
            old = (old_offset, output_bases(old_out), y_before)
        if p.row_turns:

            def row_turn(turn, regs):
                regs, rows = regs[:-blocks], regs[-blocks:]
                turn_st = dict(
                    st, acc=_rows(regs[:blocks], p.nr), h=history(regs[blocks:])
                )
                turn_st |= {"out": _rows(rows, p.nr), "segs": {}}
                at = base + i64(turn) * (p.slots * RING_K * 2)

                def refill(s, slot):
                    g0 = group0(to[slot], at, s + p.slots)
                    return lambda: tensor_load(g0, g1)

                def wait_next(s):
                    rocdl.s_wait_tensorcnt(p.open)

                to_y = old_offset + turn * (16 * row_bytes), *old[1:]
                stages(None, p.slots, turn_st, refill, wait_next, to_y)
                regs = _flat(turn_st["acc"]) + _flat(_flat(turn_st["h"]))
                return regs + rows[p.nr :] + nothing[: p.nr]

            regs = [zero] * blocks + _flat(_flat(st["h"])) + _flat(st["out"])
            regs = _for(p.mr, regs, row_turn)
            st["acc"], st["h"] = _rows(regs[:blocks], p.nr), history(
                regs[blocks:-blocks]
            )
        elif p.head:
            stages(0, p.head, st, *hooks(0), old)
        if p.gated and not p.single:
            # The last tile needs no head any more, but the end of the code: a gated kernel is longer than the cache
            _if(go(), lambda: None, lambda: prefetch_code_end(code, 32, 4))
        if p.turns:

            def middle(turn, regs):
                turn_st = dict(
                    st, acc=_rows(regs[:blocks], p.nr), h=history(regs[blocks:])
                )
                at = base + i64(turn) * (p.slots * RING_K * 2)

                def refill(s, slot):
                    g0 = group0(to[slot], at, p.head + s + p.slots)
                    return lambda: tensor_load(g0, g1)

                def wait_next(s):
                    rocdl.s_wait_tensorcnt(p.open)

                stages(None, p.slots, turn_st, refill, wait_next)
                return _flat(turn_st["acc"]) + _flat(_flat(turn_st["h"]))

            regs = _flat(st["acc"]) + _flat(_flat(st["h"]))
            regs = _for(p.turns, regs, middle)
            st["acc"], st["h"] = _rows(regs[:blocks], p.nr), history(regs[blocks:])
        first = p.ks - p.tail  # in slot 0: head and middle are whole ring turns
        old = old if p.tail_stores else None
        stages(first, p.tail - 1, st, *hooks(first), old)
        last = dict(st, acc=[list(v) for v in st["acc"]], res=empty)
        last["h"] = [[list(v) for v in h] for h in st["h"]]

        def go_on():
            stages(first, p.tail, st, *hooks(first), old, p.tail - 1)
            if outputs:
                # A loop, in which the block rows move down in the registers: unrolled, the activation of a big tile
                # does not fit the instruction cache and its first execution costs up to 80 us of fetches
                count = 2 - p.mr % 2

                def store_rows(i, regs):
                    rows = _rows(regs, p.nr)
                    store_outputs(rows, offset, left, range(count), i * count)
                    return regs[count * p.nr :] + nothing[: count * p.nr]

                _for(p.mr // count, _flat(st["res"]), store_rows)
                st["res"] = _rows(nothing, p.nr)
            return _flat(_flat(st["h"])) + _flat(st["res"])

        def finish():
            last_stage((p.tail - 1) % p.slots, last)
            return [llvm.mlir_poison(ty) for ty in types]

        types = [v8b] * regs_h + [result] * blocks
        regs = finish() if p.single else _if(more, go_on, finish, types)
        if p.rem:
            px, pw, to = (v[p.rem :] + v[: p.rem] for v in (px, pw, to))
        return [*nxt, offset, out, *px, *pw, *to, *st["y_old"], *regs]

    # The stores before the first tile are out of range, so their data can be anything
    no_y, nothing = [llvm.mlir_poison(v4i)] * olds, [llvm.mlir_poison(result)] * blocks
    init = [*first_tile, i32(RING_DROP), out0, *px0, *pw0, *dst0]
    init += [*no_y, *h0, *nothing]
    if p.single:
        tile_loop(i32(0), init)
    else:
        _for(rounds, init, tile_loop)


@functools.lru_cache(maxsize=128)
def build_gemm_tdm_ring_gfx1250(
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    fp32_out: bool,
    add_residual: bool,
    ldy: int,
    opts: tuple = (),
    gated: tuple = (),
    device_id: int = 0,
):
    tile = (tile_m, tile_n, cluster_m, cluster_n)
    grouped_lds = "grouped_lds" in opts
    if grouped_lds and (
        frozenset(opts) != {"single", "grouped_lds"}
        or fp32_out or gated or add_residual or ldy != n
        or cluster_m not in (1, 2, 4) or cluster_n not in (1, 2, 4)
    ):
        raise ValueError("grouped LDS reads require a plain single-round BF16 output")
    p = TdmRingPlan(
        n, k, *tile, 4 if fp32_out else 2, add_residual, ldy, opts=opts, gated=gated
    )

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, m: fx.Int32):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        _tdm_ring_body(x, w, y, m, fx.Int32(fx.ptrtoint(shared.data.ptr)), p, grouped_lds=grouped_lds)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        m: fx.Int32,
        workgroups: fx.Int32,
        stream: fx.Stream,
    ):
        if p.cs > 1:
            kernel(
                x, w, y, m, value_attrs={"rocdl.cluster_dims": f"{p.cs},1,1"}
            ).launch(
                grid=(workgroups, 1, 1),
                block=(4 * WAVE_SIZE, 1, 1),
                stream=stream,
                cluster=(p.cs, 1, 1),
            )
        else:
            kernel(x, w, y, m).launch(
                grid=(workgroups, 1, 1),
                block=(4 * WAVE_SIZE, 1, 1),
                stream=stream,
            )

    kernel._func.__name__ = (
        f"hgemm_tdmring_bf16_n{n}_k{k}_t{tile_m}x{tile_n}x{RING_K}x{p.slots}"
        f"_c{cluster_m}x{cluster_n}{'_fp32' if fp32_out else ''}"
        f"{'_residual' if add_residual else ''}{f'_ldy{ldy}' if ldy != n else ''}"
        f"{''.join('_' + o for o in sorted(opts))}{'_gated' if gated else ''}"
    )
    launch.compile_hints["waves_per_eu"] = 1  # all 1024 VGPRs
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    if grouped_lds:
        launch.compile_hints["llvm_options"].pop("amdgpu-expert-scheduling-mode", None)
    return launch


# TDM split-K GEMM for M <= 256 and a large K: Y[M,N] = X[M,K] @ W[N,K]^T for BF16 inputs that are contiguous along K.
#
# A cluster of split_k x cluster_m x cluster_n workgroups shares its tensor loads: cluster_m row groups share W and
# cluster_n column groups share X, the split_k peers of a group split K. A workgroup owns 64 or 128 rows and a few blocks
# of 16 columns. It goes through its K range in phases: the X part of a phase moves into the registers of the 4 waves,
# then one W tile per column block streams through the LDS. So the first products wait for a small part of X only, and
# the requests for most of W go out at the start. With `pairs` two waves share their rows and split K, so every W
# fragment serves twice as many products (LDS reads and tensor loads together do not go above about 250 B/clk per CU),
# and the two halves of the sums meet in the LDS.
#
# The FP32 sums of all blocks stay in registers until the last phase. The peers go through the blocks in rotated order:
# the sums that a peer needs for its own blocks (always the last ones) were sent before it is done with them.
SPLITK_AHEAD = (
    8  # K steps from the load of a W fragment to its product, half of it for pairs
)
SPLITK_ARRAY = 16  # CUs of a shader array: a cluster lies inside one
SPLITK_FIRST_W = 8  # W tiles asked for behind the first X part, two per wave


class TdmSplitKPlan:
    """Compile-time layout and order of the work. A K step is one WMMA, 32 values.

    A workgroup has nb = own * split_k + extra column blocks. First come the extra blocks (the same block for all peers,
    which share out its rows), then the blocks of the other peers in rotated order, then its own blocks.
    """

    def __init__(
        self,
        n,
        k,
        groups_m,
        tile_m,
        cluster_m,
        cluster_n,
        split_k,
        phases,
        pairs,
        y_bytes,
    ):
        if (
            min(n, k, cluster_m, cluster_n, phases) <= 0
            or groups_m < cluster_m
            or split_k <= 1
            or pairs not in (0, 1)
        ):
            raise ValueError("invalid TDM split-K dimensions")
        self.n, self.k, self.yb, self.s, self.ph = n, k, y_bytes, split_k, phases
        self.cm, self.cn = cluster_m, cluster_n
        self.cs = split_k * cluster_m * cluster_n
        self.mr = tile_m // 64  # blocks of 16 rows that a wave owns
        self.pairs, self.waves = pairs, 1 + pairs  # waves that share their rows
        self.blocks = self.mr * self.waves  # blocks of 16 rows that a wave works on
        # K ranges are whole 128 B lines; the first `more` peers have one more
        self.lines, self.more = divmod(k // 64, split_k)
        # lines of a phase, K steps of a wave in a phase
        self.part = -(-(self.lines + (self.more > 0)) // phases)
        self.ks = self.part * 2 // self.waves
        # odd multiple of 16 B: the rows of a fragment are on different banks
        self.pitch = self.part * 128 + 16
        self.tile = 16 * self.pitch  # LDS bytes of 16 rows of a phase
        self.groups = groups_m // cluster_m  # clusters that share a column range
        # a cluster takes cluster_n neighbouring column blocks at a time
        self.wide = -(-(n // 16) // cluster_n)
        self.cols = min(
            RING_CUS // SPLITK_ARRAY * (SPLITK_ARRAY // self.cs) // self.groups,
            self.wide,
        )
        self.clusters = self.cols * self.groups
        if self.cols < 1:
            raise ValueError("no TDM split-K cluster fits")
        self.nb = max(-(-self.wide // self.cols), split_k)
        self.own, self.extra = divmod(self.nb, split_k)
        self.sends = self.nb - self.own
        self.sum_bytes = tile_m * 16 * 4  # FP32 sums of a block
        # LDS: X part, slots of the W tiles, two buffers for the sums that go to the other wave of a pair
        self.xt, self.tiles = 4 * self.mr, self.nb * phases
        halves = 2 * self.sum_bytes * pairs
        self.slots = min((RING_LDS - halves) // self.tile - self.xt, self.tiles)
        self.lds = (self.xt + self.slots) * self.tile + halves
        self.ahead = min(SPLITK_AHEAD // self.waves, self.ks)
        # K step with the barrier wait for the next W tile
        self.wait = self.ks - self.ahead
        self.signal = max(self.wait - 4 + self.waves, 0)
        self.send = (
            min(1, max(0, self.signal - 1)) if not pairs else min(4, self.signal)
        )  # K step with the stores of the last block's sums
        # K steps that a used W fragment stays in its register
        self.hold = -(-4 // self.blocks)
        # sums of a column group: [block, sender, rows]
        self.group_bytes = self.sends * split_k * self.sum_bytes
        self.workspace = self.clusters * cluster_m * cluster_n * self.group_bytes
        ok = (
            self.cs <= SPLITK_ARRAY
            and {cluster_m, cluster_n} <= {1, 2, 4}
            and self.slots >= min(3, self.tiles)
            and (phases - 1) * self.part < self.lines
            and split_k > 1
            and tile_m in (64, 128)
            and self.mr <= split_k
        )
        if not ok or k % 64 or n % 16 or groups_m % cluster_m:
            config = f"{split_k=} {cluster_m=} {cluster_n=} {phases=} {pairs=}"
            raise ValueError(f"no TDM split-K plan for N={n} K={k} {config}")
        # Stage-split deferred-own exchange pipeline (pairs=0): run all sends blocks across the last
        # defer_ph phases first, then overlap deferred own WMMAs with store drain (n_pre) and partial loads (n_post).
        self.defer_ph = 0
        self.n_pre = 0
        self.n_post = 0
        if not pairs and self.own > 0 and self.sends > 0:
            x_v = self.blocks * self.ks * 8
            acc_v = self.nb * self.blocks * 8
            rx_loads = (
                self.extra * (self.s - 1) + (self.sends - self.extra) * self.mr
            ) * 2
            rx_v = rx_loads * 4
            tile_cyc = self.ks * self.blocks * 8
            best = (1, 0, 1)
            for cand in range(1, self.ph + 1):
                n_own = cand * self.own
                slot_cap = n_own if self.slots >= self.tiles else max(0, self.slots - 2)
                n_post = min(n_own, slot_cap, max(1, 1250 // max(tile_cyc, 1)))
                n_pre = n_own - n_post
                pre_ph = n_pre // self.own
                peak_w3 = (
                    (self.own + self.extra) * self.blocks * 8
                    + rx_v
                    + (cand - pre_ph) * x_v
                    + 160
                )
                if (
                    peak_w3 > 960
                    and n_post > self.own
                    and (n_pre + self.own) * tile_cyc <= 650
                ):
                    n_pre += self.own
                    n_post -= self.own
                    pre_ph = n_pre // self.own
                    peak_w3 = (
                        (self.own + self.extra) * self.blocks * 8
                        + rx_v
                        + (cand - pre_ph) * x_v
                        + 160
                    )
                peak_s1 = acc_v + cand * x_v + 150
                if cand == 1 or max(peak_s1, peak_w3) <= 985:
                    best = (cand, n_pre, n_post)
            self.defer_ph, self.n_pre, self.n_post = best
        h0 = self.ph - self.defer_ph
        self.schedule = (
            [(h, t) for h in range(h0) for t in range(self.nb)]
            + [(h, t) for h in range(h0, self.ph) for t in range(self.sends)]
            + [(h, t) for h in range(h0, self.ph) for t in range(self.sends, self.nb)]
        )

    def step(self, t):
        """What a workgroup does as its t-th block: (kind, round, index)."""
        if t < self.extra:
            return "extra", 0, t
        t -= self.extra
        if t < self.own * (self.s - 1):
            return "other", *divmod(t, self.s - 1)
        return "own", t - self.own * (self.s - 1), 0


def _tdm_splitk_body(x, w, y, sums, m, lds, p):
    raw, i32, i64 = fx.as_ir_value, fx.Int32, fx.Int64
    v4i, v8i = _vec(4, T.i32), _vec(8, T.i32)
    v8b, v16b = _vec(8, T.bf16), _vec(16, T.bf16)
    v4f, v8f = _vec(4, T.f32), _vec(8, T.f32)
    ptr3 = llvm.PointerType.get(address_space=3)
    order = lambda: rocdl.sched_barrier(0)
    policy = lambda v: ir.IntegerAttr.get(T.i32, v)
    wave = _local(i32(rocdl.wave_id()))
    lane = i32(fx.thread_idx.x) & (WAVE_SIZE - 1)

    def signal_cluster():
        leader = _likely(_local(wave) == 0)
        _if(leader, lambda: rocdl.s_barrier_signal(CLUSTER_BARRIER))

    signal_cluster()
    cl, rank = i32(rocdl.cluster_id_x(T.i32)), i32(rocdl.cluster_workgroup_id_x())
    # ---- place of this workgroup: K peer, row group, column group
    # Two projection shapes have fewer column blocks than K peers. Keep
    # the cluster schedule and the same seven-way FP32 reduction order.
    seven = (p.k, p.s, p.cm, p.cn, p.ph, p.pairs, p.yb) == (
        7168,
        7,
        1,
        2,
        2,
        0,
        2,
    ) and (p.cols, p.nb, p.own, p.extra, p.groups) == (16, 7, 1, 0, 1)
    four = seven and p.n == 2048 and p.mr == 1
    six = seven and p.n == 3072 and p.mr == 2
    peer, rest = rank % p.s, _udiv(rank, p.s)
    row_peer, col_peer = rest % p.cm, _udiv(rest, p.cm)
    row0 = ((cl % p.groups) * p.cm + row_peer) * (64 * p.mr) + wave * (16 * p.mr)
    cl_n = _udiv(cl, p.groups)
    start = _udiv(cl_n * p.wide, p.cols)
    count = _udiv((cl_n + 1) * p.wide, p.cols) - start

    def wrap(v):  # v in 0 .. 2 split_k - 1
        return (v >= p.s).select(v - p.s, v)

    def column(t):
        """Is there a t-th block, and its first column."""
        if four:
            # Four valid blocks per column group. Slots 0..2 are the next three
            # owners. Senders 4..6 also send to their modulo-four owner at slot 3.
            if t < 3:
                b = (peer + (1 + t)) & 3
            elif t == 3:
                b = (peer >= 4).select(peer & 3, i32(4))
            elif t < 6:
                b = i32(4)
            else:
                b = peer
        else:
            kind, r, i = p.step(t)
            if kind == "extra":
                b = i32(p.own * p.s + i)
            else:
                b = r * p.s + (wrap(peer + (1 + i)) if kind == "other" else peer)
        col = ((start + b) * p.cn + col_peer) * 16
        return (b < count) & (col < p.n), col

    # ---- tensor loads; what is behind the K range in an LDS row becomes 0
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()
    row_bytes, part_bytes = p.k * 2, p.part * 128
    k0 = (peer * p.lines + fx.min(peer, i32(p.more))) * 128  # bytes
    range_bytes = i32(p.lines * 128)
    if p.more:
        range_bytes = range_bytes + (peer < p.more).select(i32(128), i32(0))
    exact = not p.more and p.ph * p.part == p.lines
    widths = [
        (
            i32(part_bytes)
            if exact
            else fx.max(i32(0), fx.min(i32(part_bytes), range_bytes - h * part_bytes))
        )
        for h in range(p.ph)
    ]

    def tensor_load(dst, addr, mask, width, valid, rows, policy=0):
        words = [
            mask,
            width << 16,
            valid << 16,
            i32(p.pitch << 16),
            i32(rows),
            i32(row_bytes),
            i32(1 << 16),
            i32(0),
        ]
        g1 = vector.from_elements(v8i, [raw(v) for v in words])
        lo = i32(arith.trunci(T.i32, raw(addr)))
        hi = i32(arith.trunci(T.i32, arith.shrui(raw(addr), raw(i64(32)))))
        words = (i32(1), dst, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        g0 = vector.from_elements(v4i, [raw(v) for v in words])
        rocdl.tensor_load_to_lds(g0, g1, z4, z4, z8, cache_policy=policy)
        # Keep a vector no-op adjacent to every gfx1250 tensor issue. It takes the descriptors, so that none of their
        # registers gets free, and is loaded again, between the two.
        rocdl.sched_barrier(0)
        llvm.inline_asm(None, [g0, g1], "v_nop", "s,s", has_side_effects=True)
        rocdl.sched_barrier(0)

    # a multicast goes to the peers with the same K range and the same rows (X) or columns (W)
    bit = lambda cm, cn: 1 << (p.s * (cm + p.cm * cn))
    mask_x = (
        i32(sum(bit(0, i) for i in range(p.cn))) << (peer + row_peer * p.s)
        if p.cn > 1
        else i32(0)
    )
    mask_w = (
        i32(sum(bit(i, 0) for i in range(p.cm))) << (peer + col_peer * (p.s * p.cm))
        if p.cm > 1
        else i32(0)
    )
    x_rows = fx.max(i32(0), fx.min(_local(i32(16 * p.mr)), m - row0))
    x_base = (
        i64(fx.ptrtoint(x)) + i64((row0 < m).select(row0, i32(0))) * row_bytes + i64(k0)
    )
    w_base = i64(fx.ptrtoint(w)) + i64(k0)
    x_lds = lds + wave * (p.mr * p.tile)  # every wave loads the rows that it owns
    # LDS tile of W tile u = phase * nb + block
    w_slot = lambda u: p.xt + u % p.slots
    # requests of every wave, position of a request in the order of its wave
    issued, place = [0] * 4, {}

    def issue_x(h):
        for i in range(4):
            place["x", h, i] = issued[i]
            issued[i] += 1
        tensor_load(
            x_lds, x_base + h * part_bytes, mask_x, widths[h], x_rows, 16 * p.mr
        )

    def issue_w(u):
        """W tile u, loaded by wave u % 4."""
        h, t = p.schedule[u]
        place["w", u] = issued[u % 4]
        issued[u % 4] += 1

        def load():
            inside, col = column(t)
            at = w_base + i64(inside.select(col, i32(0))) * row_bytes + h * part_bytes
            tensor_load(
                lds + w_slot(u) * p.tile,
                at,
                mask_w,
                widths[h],
                inside.select(i32(16), i32(0)),
                16,
                int(p.groups == 1),  # TH_LOAD_NT if no other cluster reads this W
            )

        _if(wave == u % 4, load)

    def wait_x(h):
        """Exactly up to the X part, not up to the W tiles that a wave asked for behind it."""
        behind = [issued[i] - 1 - place["x", h, i] for i in range(4)]
        for c in sorted(set(behind)):
            waves = [i for i in range(4) if behind[i] == c]
            if len(waves) == 4:
                rocdl.s_wait_tensorcnt(c)
                continue
            cond = wave == waves[0]
            for i in waves[1:]:
                cond = cond | (wave == i)
            _if(cond, lambda c=c: rocdl.s_wait_tensorcnt(c))

    def wait_w(u):
        _if(
            wave == u % 4,
            lambda: rocdl.s_wait_tensorcnt(issued[u % 4] - 1 - place["w", u]),
        )

    def barrier():
        rocdl.s_barrier_signal(WG_BARRIER)
        rocdl.s_barrier_wait(WG_BARRIER)
        order()

    order()
    cluster_wait()  # the peers of a multicast must be there before its first request
    order()
    issue_x(0)
    asked = min(
        p.slots, SPLITK_FIRST_W
    )  # more W in front delays X and the first products
    for u in range(asked):
        issue_w(u)
    order()
    prefetch_kernel_code(4)  # as in the ring kernel
    order()

    # ---- LDS addresses: one register for as many tiles as fit in the 16-bit instruction offset
    per_reg = max(1, min(4, 1 + (65535 - (p.ks * 64 + 32)) // p.tile))
    lane_at = (lane & 15) * p.pitch + (lane >> 4) * 16
    if p.pairs:
        lane_at = lane_at + (wave & 1) * (p.ks * 64)
    w_regs = [
        _fence(lds + b * per_reg * p.tile + lane_at)
        for b in range(-(-(p.xt + p.slots) // per_reg))
    ]
    # the rows that this wave owns, then those of its partner
    x_regs = [_fence(x_lds + lane_at)]
    if p.pairs:
        x_regs.append(_fence(lds + (wave ^ 1) * (p.mr * p.tile) + lane_at))
        halves = lds + (p.xt + p.slots) * p.tile + lane * 16
        give = _fence(halves + (wave ^ 1) * (p.mr * 1024))
        take = _fence(halves + wave * (p.mr * 1024))
    lds_ptr = lambda at: llvm.inttoptr(ptr3, raw(at))

    def fragment(base, at):
        """Two 16 B loads per lane: 32 K values of 16 rows."""
        return [
            llvm.load(v8b, lds_ptr(base + (at + h * 32)), alignment=16)
            for h in range(2)
        ]

    def w_fragment(u, j):
        if four and p.schedule[u][1] in (4, 5):
            return None
        b, i = divmod(w_slot(u), per_reg)
        return fragment(w_regs[b], i * p.tile + j * 64)

    join = lambda h: llvm.shufflevector(v16b, *h, list(range(16)))

    # ---- FP32 sums between the peers, and the output
    def buffer(ptr, size):
        ptr = rocdl.make_buffer_ptr(ptr, num_records_bytes=size)
        return rocdl.get_buffer_rsrc(ptr)

    ldy = p.n * p.yb
    y_rsrc, sums_rsrc = buffer(y, i64(m) * ldy), buffer(sums, i64(p.workspace))
    sums_at = ((cl * p.cm + row_peer) * p.cn + col_peer) * p.group_bytes + wave * (
        p.mr * 1024
    )
    # Group 4 has one 16-row chunk per wave. In group 6, suppress
    # transfers for each missing 16-row chunk and absent column.
    if four:
        lane_sums = _fence((row0 < m).select(lane * 16, i32(RING_DROP)))
        lane_rx = _fence(((row0 < m) & (peer < 4)).select(lane * 16, i32(RING_DROP)))
    elif not six:
        lane_sums = lane_rx = _fence(lane * 16)

    def sum_lane(t, a):
        valid = (row0 + a * 16 < m) & column(t)[0]
        return _fence(valid.select(lane * 16, i32(RING_DROP)))

    lane_y = _fence((lane & 15) * ldy + (lane >> 4) * (8 * p.yb))
    # LLVM otherwise keeps the add instead of an instruction offset
    nuw = arith.IntegerOverflowFlags.nuw
    add = lambda v, c: arith.addi(raw(v), raw(i32(c)), overflow_flags=nuw)

    def split(v, h):
        half = llvm.shufflevector(v4f, v, v, list(range(4 * h, 4 * h + 4)))
        return llvm.bitcast(v4i, half)

    def merge(lo, hi):
        lo, hi = llvm.bitcast(v4f, lo), llvm.bitcast(v4f, hi)
        return llvm.shufflevector(v8f, lo, hi, list(range(8)))

    slot = lambda t, sender: sums_at + (t * p.s + sender) * p.sum_bytes
    # one SGPR for the stores of all blocks: a store reads its registers late, and an SGPR written
    # right after it (as a varying block offset would be) makes the wave wait for that read
    send_at = rocdl.readfirstlane(T.i32, raw(slot(0, peer)))
    sent = []  # sums on their way: their registers stay until the loop is done

    def send(t, acc):
        for a, h in itertools.product(range(p.mr), range(2)):
            raw_rocdl.raw_ptr_buffer_store(
                split(acc[a], h),
                sums_rsrc,
                add(
                    sum_lane(t, a) if six else lane_sums,
                    t * p.s * p.sum_bytes + a * 1024 + h * 512,
                ),
                send_at,
                aux=policy(CPOL_DEV | 3),
            )
        sent.extend(acc)

    def fetch(at, a):
        """Row block a of the sums at `at`."""
        return [
            raw_rocdl.raw_ptr_buffer_load(
                v4i,
                sums_rsrc,
                add(sum_lane(p.nb - 1, a) if six else lane_rx, a * 1024 + h * 512),
                raw(at),
                aux=policy(CPOL_DEV),
            )
            for h in range(2)
        ]

    def _keep_s(v):
        llvm.inline_asm(None, [raw(v)], "", "s", has_side_effects=True)

    out_pins = []

    def output(t, a, total, record=True):
        """Row block a of this wave; outside of Y the offset is past the buffer."""
        inside, col = column(t)
        to = raw(
            _local(inside.select(col * p.yb + (row0 + a * 16) * ldy, i32(RING_DROP)))
        )
        v = (
            [llvm.bitcast(v4i, arith.truncf(v8b, total))]
            if p.yb == 2
            else [split(total, h) for h in range(2)]
        )
        for h, piece in enumerate(v):
            raw_rocdl.raw_ptr_buffer_store(
                piece, y_rsrc, add(lane_y, h * 16), to, aux=policy(0)
            )
            if record:
                out_pins.append(("v", piece))
        if record:
            out_pins.append(("s", to))
        return v, to

    # row block a of an extra block e belongs to peer (rows of the group before it + e) % split_k
    mine = _local(wrap(peer + p.s - (wave * p.mr) % p.s))
    arrived_extra = {}
    arrived_other = [[[] for _ in range(p.mr)] for _ in range(p.own)]
    rx_extra_plans = {}
    rx_other_at = [[None] * (p.s - 1) for _ in range(p.own)]
    rx_pins = []

    def prep_receive():
        """Compute partial-sum addresses before cluster_wait so SALU hides behind peer skew."""
        for t in range(p.extra):
            have, a_own = mine == t % p.s, i32(0)
            for a in range(1, p.mr):
                hit = mine == (a + t) % p.s
                have, a_own = have | hit, hit.select(i32(a), a_own)
            a_own_s = _local(a_own)
            at = [
                _local(slot(t, wrap(peer + d)) + a_own_s * 1024) for d in range(1, p.s)
            ]
            rx_extra_plans[t] = (have, a_own_s, at)
        for t in range(p.extra, p.sends):
            _, r, i = p.step(t)
            sender = wrap(peer + (p.s - 1 - i))
            # Same source order as the branch and the same FP32 additions.
            ticket = ((peer - sender + 7) & 3) if four else t
            rx_other_at[r][i] = _local(slot(ticket, sender))

    def issue_receive():
        """Issue extra loads first, then other loads grouped by (own block r, row block a)."""
        for t in range(p.extra):
            have, a_own_s, at = rx_extra_plans[t]
            types = [v4i] * (2 * len(at))
            nothing = lambda types=types: [llvm.mlir_poison(v4i)] * len(types)
            arrived_extra[t] = (
                have,
                a_own_s,
                _if(
                    have,
                    lambda at=at: [v for o in at for v in fetch(o, 0)],
                    nothing,
                    types,
                ),
            )
            rx_pins.extend(at)
        for r in range(p.own):
            for a in range(p.mr):
                for i in range(p.s - 1):
                    o = rx_other_at[r][i]
                    arrived_other[r][a].append(fetch(o, a))
                    rx_pins.append(o)

    def add_up_extra(t):
        have, a_own_s, parts = arrived_extra[t]
        nv = 1 if p.yb == 2 else 2
        res_types = [v4i] * nv + [T.i32]

        def total():
            v = accs[t][0]
            for a in range(1, p.mr):
                v = arith.select(raw(a_own_s == a), accs[t][a], v)
            for lo, hi in zip(parts[::2], parts[1::2]):
                v = arith.addf(v, merge(lo, hi))
            pieces, to = output(t, a_own_s, v, record=False)
            return pieces + [to]

        nothing = lambda: [llvm.mlir_poison(v4i)] * nv + [llvm.mlir_poison(T.i32)]
        res = _if(have, total, nothing, res_types)
        for piece in res[:nv]:
            out_pins.append(("v", piece))
        out_pins.append(("s", res[nv]))
        order()

    def finish_own(r, a):
        t = p.nb - p.own + r
        s_acc = None
        for got in arrived_other[r][a]:
            v = merge(*got)
            s_acc = v if s_acc is None else arith.addf(s_acc, v)
        output(t, a, arith.addf(accs[t][a], s_acc))
        order()

    # ---- the stream
    zero = raw(fx.full(8, 0.0, fx.Float32))
    accs = [[zero] * p.blocks for _ in range(p.nb)]
    half_at = lambda t, a, h: t % 2 * p.sum_bytes + a * 1024 + h * 512

    def x_to_registers(h):
        """The X part of phase h. Without pairs nobody else reads these tiles, so the next part follows at once."""
        if not p.pairs:
            wait_x(h)
            order()
        out = [
            [
                join(fragment(x_regs[a // p.mr], a % p.mr * p.tile + j * 64))
                for j in range(p.ks)
            ]
            for a in range(p.blocks)
        ]
        order()
        if not p.pairs and h + 1 < p.ph:
            rocdl.s_wait_dscnt(0)
            issue_x(h + 1)
            order()
        return out

    def give_half(t):
        """The sums of the partner's rows go to the partner."""
        for a, h in itertools.product(range(p.mr), range(2)):
            llvm.store(
                split(accs[t][p.mr + a], h),
                lds_ptr(give + half_at(t, a, h)),
                alignment=16,
            )
        order()

    def take_half(t):
        return [
            [
                llvm.load(v4i, lds_ptr(take + half_at(t, a, h)), alignment=16)
                for h in range(2)
            ]
            for a in range(p.mr)
        ]

    def finish(t, got):
        """All products of this workgroup for the rows of this wave are in; the sums go to the peers."""
        accs[t] = [arith.addf(accs[t][a], merge(*got[a])) for a in range(p.mr)]
        if p.step(t)[0] != "own":
            send(t, accs[t])
        order()

    h_defer0 = p.ph - p.defer_ph
    u_split = p.tiles - p.n_post
    xs_saved = {}

    if p.pairs:
        wait_x(0)
    else:
        xs = x_to_registers(0)
        if p.defer_ph and 0 >= h_defer0:
            xs_saved[0] = xs
    wait_w(0)
    order()
    barrier()
    if p.pairs:
        xs = x_to_registers(0)
    regs = {(0, j): w_fragment(0, j) for j in range(p.ahead)}
    order()
    # half: block whose two halves are on their way; ready: block without partner, its sums are ready to be sent
    held, half, got, ready = [], None, None, None
    for u in range(u_split):
        h, t = p.schedule[u]
        last = u == u_split - 1
        # with pairs all waves must have the X part in registers before the next one takes its tiles
        more_x = p.pairs and t == 0 and h + 1 < p.ph
        if t == 0 and h:
            order()
            xs = x_to_registers(h)
            if p.defer_ph and h >= h_defer0:
                xs_saved[h] = xs
        xs_cur = xs_saved[h] if (p.defer_ph and t >= p.sends and h >= h_defer0) else xs
        for j in range(p.ks):
            if j == p.send and ready is not None:
                order()
                send(ready, accs[ready])
                ready = None
                order()
            if j == p.signal and (not last or half is not None):
                order()
                if not last:
                    wait_w(u + 1)
                    if p.pairs and t == p.nb - 1:
                        wait_x(h + 1)
                if half is not None or more_x:  # sums written, X read
                    rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(WG_BARRIER)
                order()
            if j == p.wait and (not last or half is not None):
                order()
                rocdl.s_barrier_wait(WG_BARRIER)
                order()
                if half is not None:
                    got = take_half(half)
                    order()
                if more_x:
                    issue_x(h + 1)
                    order()
                # nobody reads the tile of u - 1 any more
                if asked < p.tiles and asked <= u - 1 + p.slots:
                    issue_w(asked)
                    asked += 1
                    if u == u_split - 2:
                        while asked < p.tiles and asked <= u - 1 + p.slots:
                            issue_w(asked)
                            asked += 1
                    order()
            if got is not None and j == min(p.wait + 3, p.ks - 1):
                order()
                finish(half, got)
                half = got = None
            fragments = regs.pop((u, j))
            if fragments is not None:
                f = join(fragments)
                for a in range(p.blocks):
                    accs[t][a] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                        v8f, f, xs_cur[a][j], accs[t][a]
                    )
                held.append(f)
                if len(held) > p.hold:
                    _pin(held.pop(0))
            nj = (u, j + p.ahead) if j + p.ahead < p.ks else (u + 1, j + p.ahead - p.ks)
            if nj[0] < u_split:
                regs[nj] = w_fragment(*nj)
            order()
        if h == p.ph - 1:
            if p.pairs:
                give_half(t)
                half = t
            elif p.step(t)[0] != "own" and (not four or t < 4):
                ready = t
            order()

    assert asked == p.tiles, f"unissued W tiles: {asked} < {p.tiles}"
    if ready is not None:
        order()
        send(ready, accs[ready])
        ready = None
        order()
    while held:
        _pin(held.pop(0))
    for v in sent:
        _pin(v)
    _keep_s(send_at)
    # ---- the sums of the own blocks: other half, then the peers
    if p.pairs:
        rocdl.s_wait_dscnt(0)
    rocdl.s_wait_storecnt(0)
    if p.n_post > 0 and p.cm > 1:
        # Multicast W for post-receive own tiles completes before cluster_signal
        rocdl.s_wait_tensorcnt(0)
    barrier()
    signal_cluster()
    order()
    if p.pairs:
        finish(half, take_half(half))
    prep_receive()
    _pin(lane_y)
    order()
    cluster_wait()
    order()
    issue_receive()
    order()
    for v in rx_pins:
        _keep_s(v)
    order()

    # ---- Post-receive own WMMAs overlapped with incoming partial-sum loads (zero WG barriers inside)
    if p.n_post > 0:
        if p.cm == 1:
            # Unicast W for own tiles streamed during send ack + cluster wait; publish once to all 4 waves
            rocdl.s_wait_tensorcnt(0)
            barrier()
        regs_post = {(u_split, j): w_fragment(u_split, j) for j in range(p.ahead)}
        order()
        held_post = []
        for u in range(u_split, p.tiles):
            h, t = p.schedule[u]
            xs_cur = xs_saved[h]
            for j in range(p.ks):
                f = join(regs_post.pop((u, j)))
                for a in range(p.blocks):
                    accs[t][a] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                        v8f, f, xs_cur[a][j], accs[t][a]
                    )
                held_post.append(f)
                if len(held_post) > p.hold:
                    _pin(held_post.pop(0))
                nj = (
                    (u, j + p.ahead)
                    if j + p.ahead < p.ks
                    else (u + 1, j + p.ahead - p.ks)
                )
                if nj[0] < p.tiles:
                    regs_post[nj] = w_fragment(*nj)
                order()
        while held_post:
            _pin(held_post.pop(0))
        order()
    if not six:
        _pin(lane_sums)

    for t in range(p.extra):
        add_up_extra(t)
    for r in range(p.own):
        for a in range(p.mr):
            finish_own(r, a)
    order()
    for kind, v in out_pins:
        if kind == "v":
            _pin(v)
        else:
            _keep_s(v)


def build_gemm_tdm_splitk_gfx1250(
    n: int,
    k: int,
    groups_m: int,
    tile_m: int,
    cluster_m: int,
    cluster_n: int,
    split_k: int,
    phases: int,
    pairs: bool,
    fp32_out: bool,
    device_id: int = 0,
):
    p = TdmSplitKPlan(
        n,
        k,
        groups_m,
        tile_m,
        cluster_m,
        cluster_n,
        split_k,
        phases,
        pairs,
        4 if fp32_out else 2,
    )

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(
        x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, sums: fx.Pointer, m: fx.Int32
    ):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        _tdm_splitk_body(x, w, y, sums, m, fx.Int32(fx.ptrtoint(shared.data.ptr)), p)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        sums: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x, w, y, sums, m, value_attrs={"rocdl.cluster_dims": f"{p.cs},1,1"}
        ).launch(
            grid=(p.clusters * p.cs, 1, 1),
            block=(4 * WAVE_SIZE, 1, 1),
            stream=stream,
            cluster=(p.cs, 1, 1),
        )

    kernel._func.__name__ = (
        f"hgemm_tdmsplitk_bf16_n{n}_k{k}_t{groups_m * tile_m}_{tile_m}_c{split_k}x{cluster_m}x{cluster_n}"
        f"_p{phases}{'_pairs' if pairs else ''}{'_fp32' if fp32_out else ''}"
    )
    launch.compile_hints["waves_per_eu"] = 1  # all 1024 VGPRs
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    return launch


@functools.lru_cache(maxsize=128)
def build_gemm_tdm_multi_out_gfx1250(
    outputs: tuple,
    k: int,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    device_id: int = 0,
    *,
    grouped_lds: bool = False,
):
    """The ring GEMM for a W that holds the rows of up to three GEMMs of one X, each with an output of its own.

    outputs: (kind, rows of W, betas) in the order of W, the kinds are those of ``store_outputs``. A launch takes three
    output pointers; the ones without an output are not used."""
    n = sum(rows for _, rows, _ in outputs)
    if any(rows % 32 for _, rows, _ in outputs) or tile_n % 64:
        raise ValueError("a wave takes whole pairs of 16 gate and 16 up rows")
    fp32 = any(kind == "f32" for kind, _, _ in outputs)
    tile = (tile_m, tile_n, cluster_m, cluster_n)
    p = TdmRingPlan(n, k, *tile, 4 if fp32 else 2, False, n, multi_out=True)

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(
        x: fx.Pointer,
        w: fx.Pointer,
        y0: fx.Pointer,
        y1: fx.Pointer,
        y2: fx.Pointer,
        m: fx.Int32,
    ):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        lds = fx.Int32(fx.ptrtoint(shared.data.ptr))
        to = [(*output, y) for output, y in zip(outputs, (y0, y1, y2))]
        _tdm_ring_body(x, w, y0, m, lds, p, to, grouped_lds=grouped_lds)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y0: fx.Pointer,
        y1: fx.Pointer,
        y2: fx.Pointer,
        m: fx.Int32,
        workgroups: fx.Int32,
        stream: fx.Stream,
    ):
        attrs = {"rocdl.cluster_dims": f"{p.cs},1,1"} if p.cs > 1 else {}
        extra = {"cluster": (p.cs, 1, 1)} if p.cs > 1 else {}
        kernel(x, w, y0, y1, y2, m, value_attrs=attrs).launch(
            grid=(workgroups, 1, 1), block=(128, 1, 1), stream=stream, **extra
        )

    kinds = "_".join(f"{kind}{rows}" for kind, rows, _ in outputs)
    kernel._func.__name__ = f"hgemm_tdmring_multi_out_{kinds}_k{k}_t{tile_m}x{tile_n}_c{cluster_m}x{cluster_n}"
    if grouped_lds:
        kernel._func.__name__ += "_grouped_lds"
    launch.compile_hints["waves_per_eu"] = 1
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    if grouped_lds:
        launch.compile_hints["llvm_options"].pop("amdgpu-expert-scheduling-mode", None)
    return launch
